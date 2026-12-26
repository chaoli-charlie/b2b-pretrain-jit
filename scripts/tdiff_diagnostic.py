"""Does the sampled output actually over-smooth? Measure before training again.

Every structural loss in this codebase penalises ``pred_x0``, the conditional
mean. But a conditional mean SHOULD be smoother than a real night -- that gap is
the posterior width, not an error -- and what ships is the sampler's output, not
the mean. So "the model over-smooths" is only a defect if it is true of samples.

This script measures exactly the two statistics ``temporal_difference_loss``
optimises, using that function's own ``_band_series`` so the numbers are
directly comparable to the ``tdiff_corr`` / ``tdiff_scale_penalty`` training
logs, on three signals:

  sample   a full Euler sampling run, which is what inference produces
  mean     the model's x-prediction at a fixed t, which is what the loss sees
  truth    the held-out spectrogram (the reference; ratio 1.0 by definition)

Read the ``std ratio`` column of the ``sample`` block:

  ~1.0        the blur lives only in the mean. The premise of the tdiff term is
              dead -- samples already carry the right amount of epoch-to-epoch
              variation, and no weight on it is worth a training run. Look at
              guidance scale and sampler steps instead.
  ~0.2-0.5    the blur is real in the samples. Run the fixed tdiff term, and
              check afterwards that this number moved toward 1.0.
  >> 1.0      the sampler already over-jitters; the term would push the wrong
              way, which is where the first sharp run ended up (~2.7).

The ``corr`` column says whether the variation is in the RIGHT PLACES. A ratio
near 1.0 with a corr near 0 is noise of the correct amplitude -- the failure
mode that broadband per-column striping in the sharp run's previews looks like.

Usage (one GPU, well under an hour at --windows 256):

  CKPT=.../checkpoint_054400.pt CONFIG=configs/pretrain_all_lpips_corr_patch256.yaml \
    sbatch scripts/engaging_tdiff_diagnostic.sh
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets, make_loader, valid_mask_from_epochs
from b2b_jit.perceptual import TRAIN_BANDS, TRAIN_SPECTROGRAM_FMAX, _band_series
from b2b_jit.sampling import euler_sample
from b2b_jit.train import _load_model_state, build_model
from b2b_jit.utils import amp_dtype


def band_bounds(freq_bins: int) -> dict[str, tuple[int, int]]:
    """Band edges in bin indices -- the same rounding the loss uses."""
    scale_hz = freq_bins / TRAIN_SPECTROGRAM_FMAX
    bounds = {}
    for name, (low, high) in TRAIN_BANDS.items():
        lo = int(round(low * scale_hz))
        bounds[name] = (lo, max(int(round(high * scale_hz)), lo + 1))
    return bounds


@torch.no_grad()
def first_difference_stats(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    domain: str,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Per-window std ratio and Pearson corr of band-power first differences.

    Returned per band as ``(ratio [B], corr [B])``. Unreduced on purpose: a mean
    over windows is exactly what hid the heavy tail in training, so the caller
    reports medians and quantiles.
    """
    mask = valid_mask.reshape(valid_mask.shape[0], -1).to(pred.dtype)
    pair_mask = mask[:, 1:] * mask[:, :-1]
    count = pair_mask.sum(dim=-1).clamp_min(1.0)
    out = {}
    for name, (lo, hi) in band_bounds(pred.shape[-2]).items():
        d_pred = _band_series(pred, lo, hi, domain).diff(dim=-1)
        d_true = _band_series(target, lo, hi, domain).diff(dim=-1)
        mean_p = (d_pred * pair_mask).sum(-1, keepdim=True) / count[:, None]
        mean_t = (d_true * pair_mask).sum(-1, keepdim=True) / count[:, None]
        cp = (d_pred - mean_p) * pair_mask
        ct = (d_true - mean_t) * pair_mask
        var_p = cp.pow(2).sum(-1) / count
        var_t = ct.pow(2).sum(-1) / count
        ratio = var_p.clamp_min(1e-12).sqrt() / var_t.clamp_min(1e-12).sqrt()
        corr = (cp * ct).sum(-1) / (
            cp.pow(2).sum(-1).clamp_min(1e-12).sqrt()
            * ct.pow(2).sum(-1).clamp_min(1e-12).sqrt()
        )
        out[name] = (ratio.float().cpu(), corr.float().cpu())
    return out


def quantiles(values: torch.Tensor) -> dict[str, float]:
    q = torch.tensor([0.1, 0.5, 0.9])
    lo, mid, hi = torch.quantile(values, q).tolist()
    return {"p10": lo, "median": mid, "p90": hi, "mean": float(values.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--windows", type=int, default=256, help="validation windows to score"
    )
    parser.add_argument("--steps", type=int, default=0, help="override sampling steps")
    parser.add_argument("--guidance", type=float, default=-1.0)
    parser.add_argument(
        "--mean-t",
        type=float,
        default=0.5,
        help="t at which to read the x-prediction for the 'mean' block",
    )
    parser.add_argument(
        "--weights", choices=["ema", "raw"], default="ema", help="which weights to score"
    )
    parser.add_argument("--out", default=None, help="where to write the JSON")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    overrides: dict = {}
    if args.steps:
        overrides["eval_sampling_steps"] = args.steps
    if args.guidance >= 0:
        overrides["eval_guidance_scale"] = args.guidance
    # Sampling here is driven directly, not through run_validation; compiling for
    # a handful of batches costs more than it saves.
    overrides["compile_model"] = False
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
        f"windows={args.windows} steps={cfg.eval_sampling_steps} "
        f"guidance={cfg.eval_guidance_scale} mean_t={args.mean_t}",
        flush=True,
    )

    domains = ("log", "linear_norm")
    collected: dict[str, dict[str, dict[str, list[torch.Tensor]]]] = {
        source: {d: {} for d in domains} for source in ("sample", "mean")
    }
    seen = 0
    generator = torch.Generator(device="cpu").manual_seed(0)
    for batch in loader:
        if seen >= args.windows:
            break
        eeg = batch["eeg"].to(device, non_blocking=True)
        breath = batch["breath"].to(device, non_blocking=True)
        mask = valid_mask_from_epochs(
            batch["valid_epochs"].to(device), eeg.shape[-1]
        )
        with torch.no_grad():
            sample = euler_sample(
                model,
                breath,
                freq_bins=eeg.shape[-2],
                time_bins=eeg.shape[-1],
                steps=cfg.eval_sampling_steps,
                guidance_scale=cfg.eval_guidance_scale,
                noise_scale=cfg.noise_scale,
                autocast_dtype=dtype,
            )
            # The conditional mean the loss actually sees: one forward pass on a
            # partially noised true spectrogram, at a fixed t rather than a
            # sampled one so the number is reproducible across checkpoints.
            t = torch.full((eeg.shape[0],), args.mean_t, device=device)
            noise = (
                torch.randn(eeg.shape, generator=generator).to(device)
                * cfg.noise_scale
            )
            t_view = t[:, None, None, None]
            x_t = eeg * t_view + noise * (1.0 - t_view)
            with torch.autocast("cuda", dtype=dtype):
                mean_pred = model(
                    x_t, t, breath, torch.ones_like(t, dtype=torch.bool)
                ).float()

        for source, pred in (("sample", sample), ("mean", mean_pred)):
            for domain in domains:
                stats = first_difference_stats(pred, eeg, mask, domain)
                for band, (ratio, corr) in stats.items():
                    slot = collected[source][domain].setdefault(band, [])
                    slot.append(torch.stack([ratio, corr], dim=-1))
        seen += eeg.shape[0]
        print(f"  scored {seen} windows", flush=True)

    report: dict = {
        "checkpoint": str(args.checkpoint),
        "step": step,
        "config": args.config,
        "weights": args.weights,
        "windows": seen,
        "sampling_steps": cfg.eval_sampling_steps,
        "guidance_scale": cfg.eval_guidance_scale,
        "mean_t": args.mean_t,
        "stats": {},
    }
    for source in ("sample", "mean"):
        report["stats"][source] = {}
        for domain in domains:
            report["stats"][source][domain] = {}
            for band, chunks in collected[source][domain].items():
                values = torch.cat(chunks, dim=0)
                report["stats"][source][domain][band] = {
                    "std_ratio": quantiles(values[:, 0]),
                    "corr": quantiles(values[:, 1]),
                }

    for source in ("sample", "mean"):
        for domain in domains:
            print(f"\n=== {source} / {domain}")
            print(f"{'band':>6}  {'std ratio (p10/med/p90)':>28}  {'corr (med)':>10}")
            for band in TRAIN_BANDS:
                entry = report["stats"][source][domain][band]
                r, c = entry["std_ratio"], entry["corr"]
                print(
                    f"{band:>6}  {r['p10']:8.3f} {r['median']:8.3f} {r['p90']:8.3f}"
                    f"  {c['median']:10.3f}"
                )

    medians = [
        report["stats"]["sample"]["linear_norm"][band]["std_ratio"]["median"]
        for band in TRAIN_BANDS
    ]
    overall = sorted(medians)[len(medians) // 2]
    print(f"\nsample std ratio, median over bands (linear_norm): {overall:.3f}")
    if overall > 1.5:
        verdict = "samples already OVER-vary; the tdiff term would push the wrong way"
    elif overall > 0.8:
        verdict = "samples carry roughly the right variation; the blur is in the mean only -- do NOT spend a run on tdiff"
    else:
        verdict = "samples genuinely under-vary; the fixed tdiff term has something to fix"
    print(f"verdict: {verdict}")
    report["verdict"] = verdict
    report["sample_std_ratio_linear_norm"] = overall

    out = Path(args.out) if args.out else Path(cfg.output_dir) / f"tdiff_diag_{step:06d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
