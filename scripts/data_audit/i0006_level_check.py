"""Why are ~1/3 of I0006 EEG nights 70-90 dB below the site median? (BUGS_TO_FIX.md #0c)

Per night: multitaper median level (dB), raw c4_m1 stats (std, median |x|,
fraction of exact zeros, fraction of flat samples), and native_fs from the
manifest. A unit error shows as a clean power-of-ten scale difference on a
normal-looking signal; a dead channel shows as zeros or flat samples.

Usage: python scripts/data_audit/i0006_level_check.py [N]
"""
import csv
import os
import random
import sys

import numpy as np

ROOT = "/orcd/data/dinaktbi/001/b2b/datasets"
SITE = "I0006"


def main(n=60):
    random.seed(0)
    fs_of = {r["stem"]: r for r in csv.DictReader(open(f"{ROOT}/{SITE}/psg_sessions_manifest.csv"))}
    names = sorted(set(os.listdir(f"{ROOT}/{SITE}/c4_m1_multitaper")) & set(os.listdir(f"{ROOT}/{SITE}/c4_m1")))
    rows = []
    for name in random.sample(names, min(n, len(names))):
        with np.load(f"{ROOT}/{SITE}/c4_m1_multitaper/{name}") as h:
            level = float(np.median(h["data"]))
        with np.load(f"{ROOT}/{SITE}/c4_m1/{name}") as h:
            x, fs = h["data"].astype(np.float64), float(h["fs"])
        meta = fs_of.get(name[:-4], {})
        rows.append((level, float(x.std()), float(np.median(np.abs(x))), float((x == 0).mean()),
                     float((np.abs(np.diff(x)) == 0).mean()), fs, meta.get("native_fs", "?"),
                     meta.get("status", "?"), name))
    rows.sort()
    site_median = np.median([r[0] for r in rows])
    print(f"{SITE}: {len(rows)} nights, site median level {site_median:.1f} dB")
    print(f"{'gap dB':>7s} {'raw std':>10s} {'med|x|':>10s} {'zeros':>6s} {'flat':>6s} {'fs':>4s} {'native':>6s} {'status':>9s}  night")
    for level, std, med, zeros, flat, fs, native, status, name in rows:
        print(f"{level - site_median:7.1f} {std:10.2e} {med:10.2e} {zeros:6.2f} {flat:6.2f} {fs:4g} {native:>6s} {status:>9s}  {name}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
