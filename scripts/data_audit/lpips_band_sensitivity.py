"""Does LPIPS see texture equally in every EEG frequency band?

On real validation EEG spectrograms:
  1. per-row statistics: mean, temporal std (local contrast), fraction clamped at -1;
  2. per-band sensitivity: remove the fine texture of ONE band (temporal box
     smoothing, what a blurry model output looks like) and measure
     LPIPS(x, x_smoothed) / mean|x - x_smoothed| over that band. A loss that
     treats bands equally gives similar ratios;
  3. the same for candidate variants: full resolution (no 256x256 resize),
     per-row standardisation (dataset row mean/std), and both.

Usage: PYTHONPATH=$PWD python scripts/data_audit/lpips_band_sensitivity.py CONFIG [--windows N]
"""
import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets, collate, spectrogram_target
from b2b_jit.online_eval import BANDS, band_slice


def smooth_band(x, rows, k=9):
    """Temporal box smoothing of the given rows only."""
    y = x.clone()
    sub = x[:, :, rows]
    pad = F.pad(sub, (k // 2, k // 2, 0, 0), mode="replicate")
    y[:, :, rows] = F.avg_pool2d(pad, kernel_size=(1, k), stride=1)
    return y


def main():
    import lpips
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--windows", type=int, default=96)
    a = ap.parse_args()
    cfg = TrainConfig().update_from_yaml(a.config).resolve()
    _, val = build_datasets(cfg)
    random.seed(0)
    idx = random.sample(range(len(val)), a.windows)
    x = spectrogram_target(collate([val[i] for i in idx]), torch.device("cpu"), cfg.crop_len)[0][:, :1]
    x = x.clamp(-1, 1)
    F_ = x.shape[-2]
    hz = np.arange(F_) * 32.0 / F_

    print(f"{len(x)} windows, {F_} rows\n\n1. per-row statistics (every 32nd row)")
    mu = x.mean(dim=(0, 3))[0]; sd = x.std(dim=3).mean(0)[0]; clip = (x <= -0.999).float().mean(dim=(0, 3))[0]
    for r in range(0, F_, 32):
        print(f"  {hz[r]:5.1f} Hz  mean {mu[r]:+.2f}  temporal std {sd[r]:.3f}  clamped {clip[r]:.1%}")
    for name in BANDS:
        s = band_slice(name, F_)
        print(f"  band {name:5s} mean {mu[s].mean():+.2f}  temporal std {sd[s].mean():.3f}  clamped {clip[s].mean():.1%}")

    net = lpips.LPIPS(net="vgg", verbose=False).eval()
    row_mu = x.mean(dim=(0, 3), keepdim=True)
    row_sd = x.std(dim=(0, 3), keepdim=True).clamp_min(1e-3)

    def prep(z, variant):
        if "rowstd" in variant:
            z = ((z - row_mu) / row_sd / 3.0).clamp(-1, 1)
        if "full" not in variant:
            z = F.interpolate(z, size=(256, 256), mode="bilinear", align_corners=False, antialias=True)
        return z.expand(-1, 3, -1, -1)

    variants = ["current", "full", "rowstd", "rowstd+full"]
    print("\n2./3. LPIPS change per unit pixel change when ONE band loses its texture (higher = more sensitive)")
    print(f"  {'band':6s} {'pixel L1':>9s}" + "".join(f"{v:>14s}" for v in variants))
    res = {v: {} for v in variants}
    with torch.no_grad():
        for name in BANDS:
            rows = band_slice(name, F_)
            y = smooth_band(x, rows)
            l1 = float((x - y)[:, :, rows].abs().mean())
            line = f"  {name:6s} {l1:9.4f}"
            for v in variants:
                d = []
                for s in range(0, len(x), 16):
                    d.append(net(prep(x[s:s + 16], v), prep(y[s:s + 16], v)).view(-1))
                ratio = float(torch.cat(d).mean()) / max(l1, 1e-6)
                res[v][name] = ratio
                line += f"{ratio:14.3f}"
            print(line)
    # band-balanced LPIPS (b2b_jit.perceptual.SpectrogramLPIPS mode="bands"), equal weights,
    # then the weights that equalise it (w_b ~ 1 / sensitivity_b), re-measured
    from b2b_jit.perceptual import SpectrogramLPIPS
    for label, weights in (("bands_equal", ()), ("bands_calib", None)):
        if weights is None:
            s = np.array([res["bands_equal"][b] for b in BANDS])
            weights = tuple((1 / s) / (1 / s).mean())
            print(f"\n  calibrated lpips_band_weights: [{', '.join(f'{w:.3f}' for w in weights)}]")
        mod = SpectrogramLPIPS(mode="bands", band_weights=weights, freq_bins=F_).eval()
        res[label] = {}
        line = f"  {label:12s}"
        with torch.no_grad():
            for name in BANDS:
                rows = band_slice(name, F_)
                y = smooth_band(x, rows)
                l1 = float((x - y)[:, :, rows].abs().mean())
                d = torch.stack([mod(x[s:s + 16], y[s:s + 16])
                               for s in range(0, len(x), 16)])
                res[label][name] = float(d.mean()) / max(l1, 1e-6)
                line += f" {name} {res[label][name]:.3f}"
        print(line)
    variants += ["bands_equal", "bands_calib"]
    print("\n  max/min ratio across bands (1 = balanced):")
    for v in variants:
        vals = np.array(list(res[v].values()))
        print(f"    {v:12s} {vals.max() / vals.min():6.2f}   (weakest band: {min(res[v], key=res[v].get)})")


if __name__ == "__main__":
    main()
