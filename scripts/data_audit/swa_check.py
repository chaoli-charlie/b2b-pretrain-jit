"""Night-level SWA agreement (online_eval.swa_window_stats / swa_summary) for a
checkpoint on a validation subset, outside training.

Usage: PYTHONPATH=$PWD python scripts/data_audit/swa_check.py CONFIG CKPT [--per-cohort N]
"""
import argparse
import random

import numpy as np
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets, collate, spectrogram_target
from b2b_jit.online_eval import fixed_noise, generate, swa_summary, swa_window_stats
from b2b_jit.train import _load_model_state, build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("ckpt")
    ap.add_argument("--per-cohort", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    cfg = TrainConfig().update_from_yaml(a.config)
    cfg.compile_model = False
    cfg.attention_impl = "einsum" if not torch.cuda.is_available() else cfg.attention_impl
    cfg = cfg.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val = build_datasets(cfg)
    random.seed(0)
    picks = []
    for cohort in sorted({r.dataset for r in val.recordings}):
        idx = [i for i, r in enumerate(val.recordings) if r.dataset == cohort]
        picks += random.sample(idx, min(a.per_cohort, len(idx)))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_model(cfg); _load_model_state(model, ck["ema"]); model.to(device).eval()
    rows, truth_rows, cohorts = [], [], []
    for s in range(0, len(picks), a.batch):
        batch = collate([val[i] for i in picks[s:s + a.batch]])
        spec, mask = spectrogram_target(batch, device, cfg.crop_len)
        bm = batch["breath_mask"].to(device) if (cfg.breath_artifact_mask or cfg.breath_flat_mask) else None
        noise = fixed_noise(cfg, spec.shape[0], cfg.eval_seed + s, device, torch.float32)
        with torch.no_grad():
            gen = generate(cfg, model, batch["breath"].to(device), cfg.eval_sampling_steps,
                           cfg.eval_guidance_scale, noise, breath_mask=bm)
        rows.append(swa_window_stats(gen[:, :1], spec[:, :1], mask[:, :1], batch["stage"]).cpu().numpy())
        cohorts += batch["dataset"]
    rows = np.concatenate(rows)
    print(f"step {ck['step']}: {len(rows)} windows from {len(set(cohorts))} cohorts")
    for k, v in swa_summary(rows, cohorts).items():
        print(f"  {k:24s} {v:8.3f}")
    ident = rows.copy(); ident[:, 0] = ident[:, 1]; ident[:, 2] = ident[:, 3]
    print("  sanity (truth vs truth): level", round(swa_summary(ident, cohorts)["swa_level_corr"], 3))


if __name__ == "__main__":
    main()
