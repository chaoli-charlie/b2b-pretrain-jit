"""Breathing time-base drift on HSP nights (BUGS_TO_FIX.md #0).

1) Per third of the night, the breathing -> EEG lag, raw vs rescaled by 24/25.
   A constant rate error shows as a lag that grows through the night and
   vanishes after rescaling; an unaffected night is broken by rescaling.
2) Prevalence: breathing epochs / EEG epochs per site, from file headers only.

Usage: python scripts/data_audit/drift_check.py
"""
import os
import random
import zipfile

import numpy as np
from scipy.ndimage import zoom

ROOT = "/orcd/data/dinaktbi/001/b2b/datasets"
NIGHTS = [
    ("I0002", "sub-I0002150036160.npz"),
    ("I0006", "sub-I0006179012166-2.npz"),
    ("I0006", "sub-I0006179008234.npz"),
    ("S0001", "sub-S0001118543219.npz"),
    ("I0003", "sub-I0003175062259.npz"),  # control: lengths already match
]
SITES = ["I0002", "I0003", "I0004", "I0006", "S0001",
         "shhs1_new", "mesa_new", "nchsdb_new", "stages_new", "bwh_new"]


def zc(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def best_lag(a, b, lags=range(-60, 61)):
    best = (None, -9)
    for L in lags:
        x, y = (a[: len(a) - L], b[L:]) if L >= 0 else (a[-L:], b[: len(b) + L])
        n = min(len(x), len(y))
        r = np.corrcoef(x[:n], y[:n])[0, 1]
        if np.isfinite(r) and r > best[1]:
            best = (L, r)
    return best


def markers(d, n, stretch):
    """Breathing-amplitude and EEG 16-32 Hz series; breathing assumed 10 Hz."""
    with np.load(f"{ROOT}/{d}/abdominal/{n}") as h:
        br = h["data"].astype(np.float64)
    if stretch != 1.0:
        br = zoom(br, stretch, order=1)
    with np.load(f"{ROOT}/{d}/c4_m1_multitaper/{n}") as h:
        E = h["data"][128:256].mean(axis=0)
    T = min(len(E), len(br) // 300)
    return np.log(br[: T * 300].reshape(T, 300).std(axis=1) + 1e-6), E[:T]


def length(path):
    """Array shape from the .npy header inside the npz, without loading data."""
    with zipfile.ZipFile(path) as z, z.open("data.npy") as f:
        v = np.lib.format.read_magic(f)
        read = (
            np.lib.format.read_array_header_1_0
            if v == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, _, _ = read(f)
    return shape


def main():
    random.seed(0)
    print("1) per-third lag (breathing -> EEG, epochs), raw vs rescaled by 24/25")
    for d, n in NIGHTS:
        row = f"   {d} {n[:24]:24s}"
        for stretch in (1.0, 24 / 25):
            B, E = markers(d, n, stretch)
            k = len(B) // 3
            thirds = [best_lag(zc(B[i*k:(i+1)*k]), zc(E[i*k:(i+1)*k]))[0] for i in range(3)]
            L, r = best_lag(zc(B), zc(E), range(-10, 11))
            tag = "raw   " if stretch == 1 else "x24/25"
            row += f" | {tag}: thirds {thirds} whole r@best={r:.2f} lag {L:+d}"
        print(row)

    print("\n2) prevalence: breathing epochs / EEG epochs, 300 sampled recordings per site")
    for d in SITES:
        if not os.path.isdir(f"{ROOT}/{d}/abdominal"):
            print(f"   {d:10s} (no abdominal)")
            continue
        names = sorted(
            set(os.listdir(f"{ROOT}/{d}/abdominal"))
            & set(os.listdir(f"{ROOT}/{d}/c4_m1_multitaper"))
        )
        ratios = []
        for n in random.sample(names, min(300, len(names))):
            with np.load(f"{ROOT}/{d}/abdominal/{n}") as h:
                fs = float(h["fs"])
            breath_epochs = length(f"{ROOT}/{d}/abdominal/{n}")[0] / fs / 30
            ratios.append(breath_epochs / length(f"{ROOT}/{d}/c4_m1_multitaper/{n}")[1])
        r = np.array(ratios)
        equal = np.abs(r - 1) < 0.003
        stretched = np.abs(r - 25 / 24) < 0.003
        print(
            f"   {d:10s} n={len(r):3d}  equal={equal.mean():.2f}  "
            f"25/24={stretched.mean():.2f}  other={1 - equal.mean() - stretched.mean():.2f}  "
            f"ratio p5/p50/p95={np.percentile(r, 5):.4f}/{np.median(r):.4f}/{np.percentile(r, 95):.4f}"
        )


if __name__ == "__main__":
    main()
