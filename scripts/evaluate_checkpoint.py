"""Evaluate a checkpoint on the full held-out fold, without training.

Reports our metrics and the b2b-comparable ones side by side, so a checkpoint can
be placed directly against b2b's logged test_fold_metrics/*.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets, make_loader
from b2b_jit.online_eval import run_validation
from b2b_jit.train import _load_model_state, build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None, help="where previews/results go")
    parser.add_argument("--eval-batches", type=int, default=0, help="0 = full fold")
    parser.add_argument("--steps", type=int, default=0, help="override sampling steps")
    parser.add_argument("--guidance", type=float, default=-1.0, help="override guidance")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    overrides: dict = {"eval_batches": args.eval_batches}
    if args.out:
        overrides["output_dir"] = args.out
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
    ema_model = build_model(cfg).to(device)
    _load_model_state(model, checkpoint["model"])
    _load_model_state(ema_model, checkpoint["ema"])
    model.eval()
    ema_model.eval()

    _, val_dataset = build_datasets(cfg)
    loader = make_loader(cfg, val_dataset, train=False)
    print(
        f"checkpoint={args.checkpoint} step={step} "
        f"val_windows={len(val_dataset)} batches={len(loader)} "
        f"steps={cfg.eval_sampling_steps} guidance={cfg.eval_guidance_scale} "
        f"compile={cfg.compile_model}",
        flush=True,
    )

    metrics = run_validation(cfg, model, ema_model, loader, device, step=step)
    payload = {
        "checkpoint": str(args.checkpoint),
        "step": step,
        "config": args.config,
        "eval_sampling_steps": cfg.eval_sampling_steps,
        "eval_guidance_scale": cfg.eval_guidance_scale,
        "val_windows": len(val_dataset),
        "metrics": metrics,
    }
    out = Path(cfg.output_dir) / f"eval_{step:06d}_s{cfg.eval_sampling_steps}_g{cfg.eval_guidance_scale:g}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")

    # b2b's reported numbers for the matching first-stage run, for context
    b2b = {
        "l1_all": (0.1465, 0.1359), "l1_delta": (0.1548, 0.1438),
        "l1_theta": (0.1414, 0.1279), "l1_alpha": (0.1418, 0.1324),
        "l1_sigma": (0.1396, 0.1283), "l1_beta": (0.1485, 0.1362),
        "b2b_bandpower_corr_delta": (0.5382, 0.5807),
        "b2b_bandpower_corr_theta": (0.3763, 0.4320),
        "b2b_bandpower_corr_alpha": (0.3946, 0.4471),
        "b2b_bandpower_corr_sigma": (0.4323, 0.4793),
        "b2b_bandpower_corr_beta": (0.5177, 0.5646),
    }
    print(f"\n{'metric':32s} {'ours(ema)':>10s} {'b2b final':>10s} {'b2b best':>10s}")
    for key, (final, best) in b2b.items():
        ours = metrics.get(f"val/ema/{key}")
        if ours is None:
            continue
        print(f"{key:32s} {ours:10.4f} {final:10.4f} {best:10.4f}")


if __name__ == "__main__":
    main()
