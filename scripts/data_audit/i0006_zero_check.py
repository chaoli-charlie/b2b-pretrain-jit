"""I0006 zero-filled EEG: prevalence by manifest status, and the zeros' structure.

1) Share of nights whose raw c4_m1 is >20% exact zeros, by manifest status
   (ok/complete = written by the latest extraction; skipped/blank = earlier).
2) For zero-filled nights: are the zeros a few long contiguous runs (gaps in
   the recording, e.g. EDF+D discontinuities filled with zeros) or scattered?
   And are the breathing channels zero at the same times?

Usage: python scripts/data_audit/i0006_zero_check.py [per_group]
"""
import csv
import os
import random
import sys

import numpy as np

ROOT = "/orcd/data/dinaktbi/001/b2b/datasets"
SITE = os.environ.get("SITE", "I0006")


def zero_runs(x, min_len):
    z = np.concatenate([[0], (x == 0).astype(np.int8), [0]])
    d = np.diff(z)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = (ends - starts) >= min_len
    return starts[keep], ends[keep]


def main(per_group=80):
    random.seed(0)
    manifest = {r["stem"]: r for r in csv.DictReader(open(f"{ROOT}/{SITE}/psg_sessions_manifest.csv"))}
    names = sorted(set(os.listdir(f"{ROOT}/{SITE}/c4_m1")))
    by_group = {"latest (ok/complete)": [], "earlier (skipped/blank)": []}
    for n in names:
        status = manifest.get(n[:-4], {}).get("status", "")
        key = "latest (ok/complete)" if status in ("ok", "complete") else "earlier (skipped/blank)"
        by_group[key].append(n)
    zero_filled = []
    print("1) nights with >20% exact-zero raw EEG")
    for key, group in by_group.items():
        sample = random.sample(group, min(per_group, len(group)))
        if not sample:
            print(f"   {key:24s} {0:6d} nights")
            continue
        fracs = []
        for n in sample:
            with np.load(f"{ROOT}/{SITE}/c4_m1/{n}") as h:
                x = h["data"]
            f = float((x == 0).mean())
            fracs.append(f)
            if f > 0.2:
                zero_filled.append(n)
        fracs = np.array(fracs)
        print(f"   {key:24s} {len(group):6d} nights | sampled {len(sample):3d}: "
              f"{(fracs > 0.2).mean():.2f} zero-filled, zero-fraction p50/p90/max "
              f"{np.median(fracs):.2f}/{np.percentile(fracs, 90):.2f}/{fracs.max():.2f}")

    print("\n2) structure of zeros in zero-filled nights (runs >= 30 s)")
    for n in zero_filled[:8]:
        with np.load(f"{ROOT}/{SITE}/c4_m1/{n}") as h:
            x, fs = h["data"], int(h["fs"])
        s, e = zero_runs(x, 30 * fs)
        covered = (e - s).sum() / len(x)
        runs = ", ".join(f"{a / fs / 3600:.1f}-{b / fs / 3600:.1f}h" for a, b in list(zip(s, e))[:4])
        line = f"   {n[:26]:26s} {len(x) / fs / 3600:.1f} h, {len(s)} runs cover {covered:.2f} [{runs}{' ...' if len(s) > 4 else ''}]"
        p = f"{ROOT}/{SITE}/abdominal/{n}"
        if os.path.exists(p):
            with np.load(p) as h:
                br, bfs = h["data"], float(h["fs"])
            # breathing samples inside the EEG zero runs (breathing may be 25/24 stretched; approximate)
            inside = np.concatenate([br[int(a / fs * bfs): int(b / fs * bfs)] for a, b in zip(s, e)]) if len(s) else np.array([])
            line += f" | breathing in those runs: {(inside == 0).mean() if inside.size else float('nan'):.2f} zero, std {inside.std() if inside.size else float('nan'):.2e}"
        print(line)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 80)
