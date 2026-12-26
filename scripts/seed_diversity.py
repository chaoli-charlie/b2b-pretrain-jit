"""Do different noise seeds produce genuinely different nights, or just jitter?

The sampler is a deterministic ODE, so the initial noise draw is the ONLY source
of variety between generations from the same breathing trace. If that variety is
structured -- different plausible sleep architectures, transitions in different
places -- then generating K samples per recording is real data augmentation for a
downstream model that consumes EEG. If it is unstructured, it is additive noise
wearing a costume, and `x + eps` would give you the same thing for 1/32 of the
compute.

The measurements, per sampler-step setting:

  diversity      RMS difference between two samples of the SAME breathing window,
                 different seeds. How much the seed changes the output at all.
  error          RMS difference between a sample and the true spectrogram.
  ratio          diversity / error. Near 0 means the seed barely matters (the
                 model ignores it and emits the mean). Near 1 means samples
                 differ from each other about as much as they differ from truth,
                 which is what a well-calibrated posterior looks like.

Then the part that decides the augmentation question -- band power per epoch is
split into a coarse component (moving average over --coarse-epochs, i.e. sleep
architecture: which stage you are in and when it changes) and the fine residual
(epoch-to-epoch texture):

  coarse_div     seed-to-seed std of the COARSE component, as a fraction of the
                 true coarse component's own std over time.
  fine_div       the same for the fine residual.

  coarse_div near 0 with fine_div large  ->  every seed gives the same night with
  different speckle. Useless as augmentation; it is a noise layer.
  coarse_div comparable to fine_div      ->  seeds really do propose different
  sleep architectures, and K samples per recording carry K different hypotheses.

Also reported: whether averaging the K samples recovers the 1-step conditional
mean (it should, if samples are honest draws around it).

  CKPT=.../checkpoint_054400.pt CONFIG=configs/pretrain_all.yaml \\
  STEPS_LIST="1 4 32" sbatch scripts/engaging_seed_diversity.sh
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets, make_loader, valid_mask_from_epochs
from b2b_jit.perceptual import TRAIN_BANDS, _band_series
from b2b_jit.sampling import euler_sample
from b2b_jit.train import _load_model_state, build_model
from b2b_jit.utils import amp_dtype
from scripts.tdiff_diagnostic import band_bounds

# The spectrogram lives in [-1, 1] and maps to dB as 2.5x + 0.5 in log10 power,
# so one x unit is 25 dB. Reporting dB keeps these numbers comparable to l1_db.
X_TO_DB = 25.0


def moving_average(x: torch.Tensor, k: int) -> torch.Tensor:
    """Centred moving average over the last axis, edges replicated."""
    if k <= 1:
        return x
    pad = (k // 2, k - 1 - k // 2)
    kernel = torch.ones(1, 1, k, device=x.device, dtype=x.dtype) / k
    flat = x.reshape(-1, 1, x.shape[-1])
    smooth = F.conv1d(F.pad(flat, pad, mode="replicate"), kernel)
    return smooth.reshape(x.shape)


@torch.no_grad()
def masked_rms(diff: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """RMS over valid epochs, per sample in the batch."""
    w = mask.expand_as(diff)
    return ((diff.pow(2) * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1.0)).sqrt()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--seeds", type=int, default=4, help="samples per window")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--guidance", type=float, default=-1.0)
    parser.add_argument(
        "--coarse-epochs",
        type=int,
        default=16,
        help="moving-average width separating sleep architecture from texture "
        "(16 epochs = 8 minutes)",
    )
    parser.add_argument("--weights", choices=["ema", "raw"], default="ema")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    overrides: dict = {"compile_model": False}
    if args.steps:
        overrides["eval_sampling_steps"] = args.steps
    if args.guidance >= 0:
        overrides["eval_guidance_scale"] = args.guidance
    cfg.update_from_mapping(overrides)
    cfg.resolve()

    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    step = int(checkpoint["step"])
    model = build_model(cfg).to(device)
    _load_model_state(model, checkpoint["ema" if args.weights == "ema" else "model"])
    model.eval()

    _, val_dataset = build_datasets(cfg)
    loader = make_loader(cfg, val_dataset, train=False)
    dtype = amp_dtype(cfg.amp_dtype)
    print(
        f"checkpoint={args.checkpoint} step={step} weights={args.weights} "
        f"windows={args.windows} seeds={args.seeds} steps={cfg.eval_sampling_steps} "
        f"guidance={cfg.eval_guidance_scale} coarse_epochs={args.coarse_epochs}",
        flush=True,
    )

    acc: dict[str, list[torch.Tensor]] = {}
    def add(key: str, value: torch.Tensor) -> None:
        acc.setdefault(key, []).append(value.detach().float().cpu())

    seen = 0
    for batch in loader:
        if seen >= args.windows:
            break
        eeg = batch["eeg"].to(device, non_blocking=True)
        breath = batch["breath"].to(device, non_blocking=True)
        mask = valid_mask_from_epochs(batch["valid_epochs"].to(device), eeg.shape[-1])
        b, _, freq, time_bins = eeg.shape

        samples = []
        for s in range(args.seeds):
            gen = torch.Generator(device="cpu").manual_seed(1000 * s + 7)
            noise = (torch.randn((b, 1, freq, time_bins), generator=gen) * cfg.noise_scale).to(device)
            with torch.no_grad():
                samples.append(
                    euler_sample(
                        model, breath, freq_bins=freq, time_bins=time_bins,
                        steps=cfg.eval_sampling_steps,
                        guidance_scale=cfg.eval_guidance_scale,
                        noise_scale=cfg.noise_scale,
                        initial_noise=noise, autocast_dtype=dtype,
                    )
                )
        stack = torch.stack(samples, dim=0)          # [K, B, 1, F, T]

        # ---- pixel-level: how much does the seed move the output at all?
        pair = []
        for i in range(args.seeds):
            for j in range(i + 1, args.seeds):
                pair.append(masked_rms(stack[i] - stack[j], mask))
        add("diversity_db", torch.stack(pair).mean(dim=0) * X_TO_DB)
        add("error_db", torch.stack(
            [masked_rms(stack[i] - eeg, mask) for i in range(args.seeds)]
        ).mean(dim=0) * X_TO_DB)
        # averaging K seeds should move toward the conditional mean
        add("mean_of_seeds_error_db", masked_rms(stack.mean(dim=0) - eeg, mask) * X_TO_DB)

        # ---- band level: is the seed changing sleep architecture or texture?
        tmask = mask.reshape(b, -1)
        for band, (lo, hi) in band_bounds(freq).items():
            true_series = _band_series(eeg, lo, hi, "log")                    # [B, T]
            series = torch.stack(
                [_band_series(stack[i], lo, hi, "log") for i in range(args.seeds)]
            )                                                                  # [K, B, T]
            coarse = moving_average(series, args.coarse_epochs)
            fine = series - coarse
            true_coarse = moving_average(true_series, args.coarse_epochs)
            true_fine = true_series - true_coarse

            def spread(x: torch.Tensor) -> torch.Tensor:
                """seed-to-seed std at each epoch, averaged over valid epochs."""
                sd = x.std(dim=0, unbiased=False)
                return (sd * tmask).sum(-1) / tmask.sum(-1).clamp_min(1.0)

            def temporal_std(x: torch.Tensor) -> torch.Tensor:
                m = (x * tmask).sum(-1, keepdim=True) / tmask.sum(-1, keepdim=True).clamp_min(1.0)
                v = (((x - m) ** 2) * tmask).sum(-1) / tmask.sum(-1).clamp_min(1.0)
                return v.clamp_min(1e-12).sqrt()

            add(f"coarse_div_{band}", spread(coarse) / temporal_std(true_coarse).clamp_min(1e-6))
            add(f"fine_div_{band}", spread(fine) / temporal_std(true_fine).clamp_min(1e-6))

        seen += b
        print(f"  {seen} windows", flush=True)

    report = {
        "checkpoint": args.checkpoint, "step": step, "weights": args.weights,
        "windows": seen, "seeds": args.seeds,
        "sampling_steps": cfg.eval_sampling_steps,
        "guidance_scale": cfg.eval_guidance_scale,
        "coarse_epochs": args.coarse_epochs,
        "stats": {k: float(torch.cat(v).median()) for k, v in acc.items()},
    }
    s = report["stats"]
    print("\n--- pixel level (dB)")
    print(f"  seed-to-seed difference : {s['diversity_db']:.3f}")
    print(f"  sample-vs-truth error   : {s['error_db']:.3f}")
    print(f"  ratio diversity/error   : {s['diversity_db'] / max(s['error_db'], 1e-6):.3f}")
    print(f"  error of the K-seed mean: {s['mean_of_seeds_error_db']:.3f}  "
          f"(lower than sample error => samples scatter around the mean)")
    print("\n--- band level: seed spread as a fraction of the true component's own variation")
    print(f"{'band':>6} {'coarse (architecture)':>22} {'fine (texture)':>16}")
    for band in TRAIN_BANDS:
        print(f"{band:>6} {s[f'coarse_div_{band}']:22.3f} {s[f'fine_div_{band}']:16.3f}")
    c = sum(s[f"coarse_div_{b}"] for b in TRAIN_BANDS) / len(TRAIN_BANDS)
    f = sum(s[f"fine_div_{b}"] for b in TRAIN_BANDS) / len(TRAIN_BANDS)
    report["coarse_div_mean"], report["fine_div_mean"] = c, f
    verdict = (
        "seeds mostly redraw TEXTURE, not architecture -- weak augmentation, close to a noise layer"
        if c < 0.25 * f or c < 0.1 else
        "seeds move sleep architecture too -- K samples carry genuinely different hypotheses"
    )
    print(f"\ncoarse {c:.3f} vs fine {f:.3f} -> {verdict}")
    report["verdict"] = verdict

    out = Path(args.out) if args.out else Path(cfg.output_dir) / f"seed_div_{step:06d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
