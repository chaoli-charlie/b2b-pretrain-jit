"""Cross-dataset EEG spectral shape near 32 Hz, plus per-night level outliers.

1) Roll-off: mean over nights of the per-night median dB spectrum, expressed
   relative to its 16-20 Hz level. A resampler anti-alias edge (HSP computes
   the multitaper from 64 Hz EEG) would show as an extra drop at 28-32 Hz.
2) Level outliers: nights whose overall median dB sits >10 dB below their
   dataset's median -- the signature of the `std > 50 -> /5` (-14 dB) hack in
   b2b-pretrain/utils_spec.compute_multitaper_spec.

Usage: python scripts/data_audit/rolloff_check.py
"""
import csv
import os
import random

import numpy as np
from scipy.signal import resample_poly

ROOT = "/orcd/data/dinaktbi/001/b2b/datasets"
N = 25
NSRR = ["shhs1_new", "shhs2_new", "mesa_new", "mros1_new", "mros2_new", "cfs_new", "chat1_new",
        "ccshs_new", "nchsdb_new", "stages_new", "wsc_new", "sof_new", "p18c_new", "bwh_new", "mgh_new"]
HSP = {"I0002": ["200", "500"], "I0003": [None], "I0004": [None], "I0006": ["200"], "S0001": ["200", "512"]}
EDGES = [16, 20, 24, 26, 28, 29, 30, 31, 32]
b = lambda f: min(int(round(f * 8)), 255)


def night(path):
    with np.load(path) as h:
        return np.median(h["data"], axis=1)


def groups():
    random.seed(0)
    for d in NSRR:
        folder = f"{ROOT}/{d}/c4_m1_multitaper"
        if os.path.isdir(folder):
            names = sorted(os.listdir(folder))
            yield d, [f"{folder}/{n}" for n in random.sample(names, min(N, len(names)))]
    for d, rates in HSP.items():
        folder = f"{ROOT}/{d}/c4_m1_multitaper"
        have = set(os.listdir(folder))
        manifest = f"{ROOT}/{d}/psg_sessions_manifest.csv"
        fs_of = {r["stem"]: r["native_fs"] for r in csv.DictReader(open(manifest))} if os.path.exists(manifest) else {}
        for rate in rates:
            names = sorted(have) if rate is None else [f"{s}.npz" for s, f in fs_of.items() if f == rate and f"{s}.npz" in have]
            if names:
                yield f"{d}@{rate or 'all'}", [f"{folder}/{n}" for n in random.sample(names, min(N, len(names)))]


def expected_edge(native):
    """Response of resample_poly(native -> 64 Hz) at the edge frequencies, dB re 18 Hz."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(native * 600)
    g = np.gcd(native, 64)
    y = resample_poly(x, 64 // g, native // g)
    seg = 64 * 30  # 30 s segments
    y = y[: len(y) // seg * seg]
    spec = np.abs(np.fft.rfft(y.reshape(-1, seg), axis=1)) ** 2
    f = np.fft.rfftfreq(seg, 1 / 64)
    s = 10 * np.log10(spec.mean(0))
    ref = s[np.argmin(abs(f - 18))]
    return [s[np.argmin(abs(f - min(e, 31.97)))] - ref for e in EDGES]


def main():
    print("1) mean spectrum relative to its 16-20 Hz level (dB), by frequency")
    print(f"   {'group':16s} {'n':>3s} " + " ".join(f"{e:>6d}" for e in EDGES) + "   drop 24->31")
    levels = {}
    for name, paths in groups():
        spectra = np.array([night(p) for p in paths])
        levels[name] = np.median(spectra, axis=1)
        mean = spectra.mean(0)
        ref = mean[b(16):b(20)].mean()
        cells = [mean[max(b(e) - 4, 0):b(e) + 1].mean() - ref for e in EDGES]
        print(f"   {name:16s} {len(paths):3d} " + " ".join(f"{c:6.1f}" for c in cells)
              + f"   {cells[EDGES.index(31)] - cells[EDGES.index(24)]:+6.1f}")
    print("   expected from resample_poly alone (white noise, re 18 Hz):")
    for native in (200, 250, 500, 512):
        print(f"   {'  ' + str(native) + '->64 Hz':16s}     " + " ".join(f"{c:6.1f}" for c in expected_edge(native)))

    print("\n2) nights > 10 dB below their dataset's median level (the /5 hack is -14 dB)")
    for name, lv in levels.items():
        gap = lv - np.median(lv)
        low = gap < -10
        print(f"   {name:16s} {low.sum():2d}/{len(lv)}  lowest gaps: {np.round(np.sort(gap)[:3], 1).tolist()}")


if __name__ == "__main__":
    main()
