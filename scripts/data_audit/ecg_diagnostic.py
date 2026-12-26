"""Is the model's ECG genuinely driven by breathing? (exclusive-modality runs)

For validation windows WITH ECG, per checkpoint: generate with real breathing,
with breathing from another night (shuffled), and with the null token. Report
ECG over-time band correlations (hr / harm / qrs) and ECG L1, against a
constant baseline (each cohort's average ECG, identical every epoch). EEG delta
and sigma over-time correlations are reported as the reference for "uses
breathing". Same 1-step fixed-noise generation as validation.

Usage: python scripts/data_audit/ecg_diagnostic.py CONFIG CKPT [CKPT ...] [--per-cohort N]
"""
import argparse
import random

import numpy as np
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets, collate, spectrogram_target
from b2b_jit.online_eval import _masked_pearson_per_sample, band_slice, fixed_noise, generate
from b2b_jit.perceptual import ecg_band_series, ecg_bands
from b2b_jit.train import _load_model_state, build_model


def per_window_corr(pred, true, mask):
    return _masked_pearson_per_sample(pred, true, mask)


def eeg_band(x, name):
    return x[:, 0, band_slice(name, x.shape[-2])].float().mean(dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--per-cohort", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    cfg = TrainConfig().update_from_yaml(a.config)
    cfg.compile_model = False
    cfg.attention_impl = "einsum" if not torch.cuda.is_available() else cfg.attention_impl
    cfg = cfg.resolve()
    BANDS = ecg_bands(cfg.ecg_kind)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val = build_datasets(cfg)
    random.seed(0)
    picks = []
    for cohort in ("cfs", "shhs1", "shhs2", "sof", "wsc"):
        idx = [i for i, r in enumerate(val.recordings) if r.dataset == cohort and r.ecg_path is not None]
        picks += random.sample(idx, min(a.per_cohort, len(idx)))
    items = [val[i] for i in picks]
    items = [it for it in items if it["ecg_mask"].sum() >= 64]
    print(f"{len(items)} validation windows with >=64 supervised ECG epochs", flush=True)
    # constant baseline: each cohort's average ECG scalogram profile
    prof = {}
    for it in items:
        m = it["ecg_mask"]
        prof.setdefault(it["dataset"], []).append(it["ecg"][0][:, m].mean(1))
    prof = {c: np.mean(v, axis=0) for c, v in prof.items()}
    perm = list(range(1, len(items))) + [0]  # shuffled pairing: breathing from the next night
    for ckpt_path in a.ckpts:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model(cfg); _load_model_state(model, ck["ema"]); model.to(device).eval()
        res = {k: {"ecg_l1": [], **{f"ecg_{b}": [] for b in BANDS}, "eeg_delta": [], "eeg_sigma": []}
               for k in ("real", "shuffled", "null")}
        base_l1 = []
        for s in range(0, len(items), a.batch):
            chunk = items[s : s + a.batch]
            batch = collate(chunk)
            spec, mask = spectrogram_target(batch, device, cfg.crop_len)
            b = spec.shape[0]
            breath = batch["breath"].to(device)
            bmask = batch["breath_mask"].to(device) if (cfg.breath_artifact_mask or cfg.breath_flat_mask) else None
            shuffled = collate([items[perm[j]] for j in range(s, s + b)])
            noise = fixed_noise(cfg, b, cfg.eval_seed + s, device, torch.float32)
            variants = {
                "real": (breath, bmask),
                "shuffled": (shuffled["breath"].to(device), shuffled["breath_mask"].to(device) if bmask is not None else None),
                "null": (breath, torch.zeros_like(bmask) if bmask is not None else torch.zeros(b, model.breath_seq_len, dtype=torch.bool, device=device)),
            }
            ecg_mask = mask[:, 1:2]; tm = ecg_mask[:, 0, 0]
            eeg_tm = mask[:, 0, 0]
            with torch.no_grad():
                for name, (br, bm) in variants.items():
                    gen = generate(cfg, model, br, cfg.eval_sampling_steps, cfg.eval_guidance_scale, noise, breath_mask=bm)
                    g_ecg, t_ecg = gen[:, 1:2], spec[:, 1:2]
                    w = ecg_mask.expand_as(g_ecg)
                    res[name]["ecg_l1"] += (((g_ecg - t_ecg).abs() * w).sum((1, 2, 3)) / w.sum((1, 2, 3))).tolist()
                    for band_name, band in BANDS.items():
                        res[name][f"ecg_{band_name}"] += per_window_corr(ecg_band_series(g_ecg, band, cfg.ecg_kind), ecg_band_series(t_ecg, band, cfg.ecg_kind), tm).tolist()
                    for band_name in ("delta", "sigma"):
                        res[name][f"eeg_{band_name}"] += per_window_corr(eeg_band(gen[:, :1], band_name), eeg_band(spec[:, :1], band_name), eeg_tm).tolist()
            for j, it in enumerate(chunk):
                m = it["ecg_mask"]
                const = prof[it["dataset"]][:, None]
                base_l1.append(float(np.abs(it["ecg"][0][:, m] - const).mean()))
        print(f"\n== {ckpt_path.split('/')[-1]} (step {ck['step']}), EMA weights, {len(items)} windows")
        names = list(BANDS)
        print(f"{'':10s} {'ECG L1':>8s} " + " ".join(f"{'ecg_' + b:>9s}" for b in names) + f" | {'eeg_delta':>9s} {'eeg_sigma':>9s}   (mean; over-time correlations per window)")
        for name, r in res.items():
            f = lambda k: np.nanmean(r[k])
            print(f"{name:10s} {f('ecg_l1'):8.4f} " + " ".join(f"{f('ecg_' + b):9.3f}" for b in names) + f" | {f('eeg_delta'):9.3f} {f('eeg_sigma'):9.3f}")
        print(f"{'constant':10s} {np.mean(base_l1):8.4f}   (each cohort's average ECG; over-time correlation undefined = no tracking)")
        first = f"ecg_{names[0]}"
        d = np.array(res["real"][first]) - np.array(res["shuffled"][first])
        print(f"real - shuffled, {first}: mean {np.nanmean(d):+.3f}, windows where real > shuffled: {np.nanmean(d > 0):.0%}", flush=True)


if __name__ == "__main__":
    main()
