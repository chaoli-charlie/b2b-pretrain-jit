"""How much HRV-spectrogram artefact falls inside the period training uses?

An "artefact block" is a sustained run (>= RUN epochs) of epochs whose median
over rows sits more than HOT dB above the night median: noisy ECG giving false
beats that pass the R-R filter looks like broadband power for many minutes,
whereas an arousal burst is at most ~10 epochs wide (5 min window). Counted
over usable epochs up to the loader's last sleep epoch (what training sees)
and over the whole file.

Usage: python scripts/data_audit/hrv_artifact_check.py [--nights N] [--hot DB] [--run EPOCHS]
"""
import argparse
import random
from pathlib import Path

import numpy as np

ROOT = Path("/orcd/data/dinaktbi/001/b2b/datasets")
COHORTS = ["shhs1_new", "shhs2_new", "mesa_new", "mros1_new", "mros2_new", "p18c_new", "ccshs_new",
           "cfs_new", "sof_new", "wsc_new", "mgh_new", "I0002", "I0003", "I0004", "I0006", "S0001"]


def runs(mask, min_len):
    out = np.zeros_like(mask)
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if j - i >= min_len:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def last_sleep(cohort, name, n):
    try:
        with np.load(ROOT / cohort / "stage" / name) as h:
            d, fs = h["data"], h["fs"]
        d = d[::30] if fs == 1 else d
        idx = np.where((d > 0) & (d <= 5))[0]
        return int(idx[-1]) if len(idx) else n - 1
    except Exception:
        return n - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=80)
    ap.add_argument("--hot", type=float, default=10.0)
    ap.add_argument("--run", type=int, default=20)
    a = ap.parse_args()
    random.seed(0)
    print(f"artefact = runs of >= {a.run} epochs with row-median > night median + {a.hot} dB")
    print(f"{'cohort':10s} {'nights':>6s} {'in-sleep %':>10s} {'whole-file %':>12s} {'nights w/ block in sleep':>25s} {'arousal-like short hot %':>25s}")
    tot = []
    for c in COHORTS:
        d = ROOT / c / "hrv_spectrograms"
        if not d.is_dir():
            continue
        names = sorted(p.name for p in d.iterdir() if p.suffix == ".npz")
        pick = random.sample(names, min(a.nights, len(names)))
        ins, whole, affected, short = [], [], 0, []
        for nm in pick:
            with np.load(d / nm) as h:
                x, u = h["data"].astype(np.float32), h["usable"].astype(bool)
            if u.sum() < 50:
                continue
            med = np.median(x[:, u])
            level = np.where(u, np.nanmedian(x - med, axis=0), -np.inf)
            hot = level > a.hot
            block = runs(hot, a.run)
            ls = last_sleep(c, nm, x.shape[1])
            uu = u[: ls + 1]
            ins.append(block[: ls + 1][uu].mean())
            whole.append(block[u].mean())
            short.append((hot & ~block)[: ls + 1][uu].mean())
            affected += block[: ls + 1].any()
        tot += ins
        print(f"{c:10s} {len(ins):6d} {100*np.mean(ins):10.2f} {100*np.mean(whole):12.2f} {affected:14d} ({affected/len(ins):4.0%}) {100*np.mean(short):20.2f}")
    print(f"all: in-sleep artefact {100*np.mean(tot):.2f}% of usable epochs")


if __name__ == "__main__":
    main()
