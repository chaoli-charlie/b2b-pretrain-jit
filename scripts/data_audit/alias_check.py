"""Do EEG spectra from 500/512/1000 Hz sources carry alias peaks that 200 Hz sessions lack?

Per night: median dB spectrum over epochs (256 bins, 0-32 Hz, 8 bins/Hz), then a
'peak' spectrum = spectrum minus its running median over +-1 Hz, which removes
the smooth 1/f shape and keeps narrow lines. Averaged per group.
"""
import csv, os, random
import numpy as np
from scipy.ndimage import median_filter

ROOT = "/orcd/data/dinaktbi/001/b2b/datasets"
random.seed(0)
N = 40
GROUPS = {"I0002": ("200", "500"), "S0001": ("200", "512"), "I0006": ("200", "1000")}
PREDICTED = {"500": (5.0, 10.0), "512": (8.0, 16.0), "1000": (10.0, 20.0)}
CONTROL = (3.0, 7.0, 13.0, 18.0, 24.0)
hz = lambda b: b / 8.0
bin_of = lambda f: int(round(f * 8))

def night(path):
    with np.load(path) as h:
        spec = h["data"]
    s = np.median(spec, axis=1)
    return s, s - median_filter(s, size=17, mode="nearest")

out = {}
for site, rates in GROUPS.items():
    fs_of = {r["stem"]: r["native_fs"] for r in csv.DictReader(open(f"{ROOT}/{site}/psg_sessions_manifest.csv"))}
    have = set(os.listdir(f"{ROOT}/{site}/c4_m1_multitaper"))
    for rate in rates:
        stems = [s for s, f in fs_of.items() if f == rate and f"{s}.npz" in have]
        pick = random.sample(stems, min(N, len(stems)))
        levels, peaks = zip(*(night(f"{ROOT}/{site}/c4_m1_multitaper/{s}.npz") for s in pick))
        out[(site, rate)] = (np.array(levels), np.array(peaks), len(stems))

def at(peaks, f):
    """Mean peak height (dB) at f, taking the max over +-0.25 Hz; and fraction of nights > 1 dB."""
    b = bin_of(f)
    v = peaks[:, max(b - 2, 0) : b + 3].max(axis=1)
    return v.mean(), (v > 1.0).mean()

for site, (ctrl, test) in GROUPS.items():
    lc, pc, nc = out[(site, ctrl)]
    lt, pt, nt = out[(site, test)]
    print(f"== {site}: {test} Hz sources (n={len(pt)} of {nt}) vs {ctrl} Hz (n={len(pc)} of {nc})")
    print(f"   {'freq':>6s}  {'kind':9s} {'peak dB '+test:>12s} {'peak dB '+ctrl:>12s}   {'nights>1dB '+test:>14s} {'nights>1dB '+ctrl:>14s}")
    for f in sorted(PREDICTED[test] + CONTROL):
        (mt, ft), (mc, fc) = at(pt, f), at(pc, f)
        kind = "PREDICTED" if f in PREDICTED[test] else "control"
        print(f"   {f:5.1f}Hz  {kind:9s} {mt:12.2f} {mc:12.2f}   {ft:14.2f} {fc:14.2f}")
    d = lt.mean(0) - lc.mean(0)
    bands = {"delta 0.5-4": (0.5, 4), "theta 4-8": (4, 8), "alpha 8-12": (8, 12), "sigma 12-16": (12, 16), "beta 16-32": (16, 32)}
    print("   mean level difference (test - control), dB: " + ", ".join(
        f"{k} {d[bin_of(a):bin_of(b)].mean():+.1f}" for k, (a, b) in bands.items()))
    # strongest narrow excess anywhere, to catch lines the prediction missed
    excess = pt.mean(0) - pc.mean(0)
    top = np.argsort(excess)[::-1][:5]
    print("   largest narrow excess in test group: " + ", ".join(f"{hz(b):.2f}Hz {excess[b]:+.2f}dB" for b in sorted(top)))
np.savez(os.environ.get("ALIAS_OUT", "alias_spectra.npz"),
         **{f"{s}_{r}_level": v[0] for (s, r), v in out.items()},
         **{f"{s}_{r}_peak": v[1] for (s, r), v in out.items()})
