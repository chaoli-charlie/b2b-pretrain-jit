"""Is a cohort's ECG scalogram frequency axis right?

Per night: the median scalogram profile over epochs (dB vs its stored `freqs`)
is compared with the median log power spectrum of the raw ECG
(datasets/<cohort>/ecg, 30 s epochs) read at scale * freqs, for several scale
factors. A right axis peaks at scale 1. Also reports, per night, the R-peak
heart rate and where the scalogram has its strongest row in 0.7-5 Hz, and the
scalogram level at 0.5x / 1x / 2x / 3x the R-peak rate (fundamental present?).

Usage: PYTHONPATH=$PWD python scripts/data_audit/scalogram_freq_axis_check.py COHORT [COHORT ...] [--nights N]
"""
import argparse
import random
from pathlib import Path

import numpy as np

from b2b_jit.hrv import clean_rr, r_peaks

ROOT = Path("/orcd/data/dinaktbi/001/b2b/datasets")
SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def night(cohort, name):
    with np.load(ROOT / cohort / "ecg_scalograms" / name) as h:
        sc, freqs, start = h["data"].astype(np.float32), h["freqs"].astype(np.float64), int(h["cached_start_epoch"])
    with np.load(ROOT / cohort / "ecg" / name) as h:
        ecg, fs = h["data"].astype(np.float64), float(h["fs"])
    per = int(30 * fs)
    n = min(sc.shape[1], len(ecg) // per - start)
    ep = ecg[start * per:(start + n) * per].reshape(n, per)
    ep = ep - ep.mean(1, keepdims=True)
    f = np.fft.rfftfreq(per, 1 / fs)
    spec = np.median(np.log(np.abs(np.fft.rfft(ep * np.hanning(per), axis=1)) ** 2 + 1e-12), 0)
    prof = np.median(sc[:, :n], 1)
    out = {}
    for s in SCALES:
        q = s * freqs
        m = (q >= 0.5) & (q <= 0.45 * fs) & (freqs <= 40)
        out[s] = np.corrcoef(prof[m], np.interp(q[m], f, spec))[0, 1]
    t, rr = clean_rr(r_peaks(ecg, fs))
    hr_hz = float(np.median(1 / rr)) if len(rr) else np.nan
    band = (freqs >= 0.7) & (freqs <= 5.0)
    peak_hz = float(freqs[band][np.argmax(prof[band])])
    lv = {k: float(np.interp(k * hr_hz, freqs, prof)) for k in (0.5, 1, 2, 3)} if np.isfinite(hr_hz) else {}
    return out, hr_hz, peak_hz, lv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohorts", nargs="+")
    ap.add_argument("--nights", type=int, default=12)
    a = ap.parse_args()
    for cohort in a.cohorts:
        names = sorted(set(p.name for p in (ROOT / cohort / "ecg_scalograms").glob("*.npz"))
                       & set(p.name for p in (ROOT / cohort / "ecg").glob("*.npz")))
        random.seed(0)
        pick = random.sample(names, min(a.nights, len(names)))
        rows = [night(cohort, nm) for nm in pick]
        best = [max(r[0], key=r[0].get) for r in rows]
        print(f"\n== {cohort} ({len(rows)} nights)")
        print("profile match r by scale:  " + "  ".join(f"{s}x {np.mean([r[0][s] for r in rows]):.2f}" for s in SCALES))
        print("best scale per night:      " + " ".join(f"{b}" for b in best))
        print(f"{'night':>5s} {'R-peak Hz':>9s} {'scal peak Hz':>12s} {'ratio':>6s} | scalogram dB at 0.5x / 1x / 2x / 3x HR")
        for i, (_, hr, pk, lv) in enumerate(rows):
            lvs = " / ".join(f"{lv[k]:6.1f}" for k in (0.5, 1, 2, 3)) if lv else "-"
            print(f"{i:5d} {hr:9.2f} {pk:12.2f} {pk / hr:6.2f} | {lvs}")


if __name__ == "__main__":
    main()
