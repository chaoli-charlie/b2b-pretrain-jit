"""How much does eval_sampling_steps cost, and what does lowering it change?

Eval has a fixed data-loading cost and a sampling cost proportional to the step
count, so the speedup from fewer steps is bounded by the former. This measures
both halves separately, and reports the metric drift alongside, because a
cheaper eval that reorders checkpoints is not a cheaper eval.
"""

from __future__ import annotations

import argparse
import time

import torch

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets, make_loader
from b2b_jit.online_eval import B2B_BANDS, b2b_pixel_corr, fixed_noise, generate
from b2b_jit.train import build_model
from b2b_jit.utils import amp_dtype, valid_mask_from_epochs


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> float:
    mask = mask.to(value.dtype)
    while mask.dim() < value.dim():
        mask = mask.unsqueeze(1)
    mask = mask.expand_as(value)
    return float((value * mask).sum() / mask.sum().clamp_min(1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_all_lpips_corr_patch256.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--recordings", type=int, default=512)
    parser.add_argument("--steps", default="4,8,16,32")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.update_from_mapping({"compile_model": False})
    cfg.resolve()
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in checkpoint["ema"].items()}, strict=True
    )
    print(f"loaded EMA weights from step {checkpoint.get('step')}")

    _, val_dataset = build_datasets(cfg)
    subset = torch.utils.data.Subset(val_dataset, range(min(args.recordings, len(val_dataset))))
    loader = make_loader(cfg, subset, train=False)

    # --- data loading alone -------------------------------------------
    start = time.perf_counter()
    batches = []
    for batch in loader:
        batches.append(batch)
    load_seconds = time.perf_counter() - start
    n = sum(b["eeg"].shape[0] for b in batches)
    print(
        f"\ndata loading: {load_seconds:6.1f} s for {n} recordings "
        f"({1000 * load_seconds / n:.1f} ms each, {cfg.num_workers} workers)\n"
    )

    # --- sampling at each step count ----------------------------------
    print(f"{'steps':>6}{'sample_s':>11}{'total_s':>10}{'l1_all':>9}{'b2b_corr_all':>14}{'vs 32':>8}")
    reference = None
    for step_count in [int(s) for s in args.steps.split(",")]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        l1_total, corr_total, seen = 0.0, 0.0, 0
        for index, batch in enumerate(batches):
            eeg = batch["eeg"].to(device)
            breath = batch["breath"].to(device)
            mask = valid_mask_from_epochs(batch["valid_epochs"].to(device), cfg.crop_len)
            noise = fixed_noise(
                cfg, eeg.shape[0], cfg.eval_seed + index * 1000, device, torch.float32
            )
            generated = generate(cfg, model, breath, step_count, cfg.eval_guidance_scale, noise)
            l1_total += masked_mean((generated - eeg).abs(), mask)
            corr_total += float(b2b_pixel_corr(generated, eeg, mask))
            seen += 1
        torch.cuda.synchronize()
        sample_seconds = time.perf_counter() - start
        l1 = l1_total / seen
        corr = corr_total / seen
        if step_count == 32:
            reference = (l1, corr)
        drift = "" if reference is None else f"{l1 - reference[0]:+.4f}"
        print(
            f"{step_count:>6}{sample_seconds:>11.1f}{load_seconds + sample_seconds:>10.1f}"
            f"{l1:>9.4f}{corr:>14.4f}{drift:>8}"
        )


if __name__ == "__main__":
    main()
