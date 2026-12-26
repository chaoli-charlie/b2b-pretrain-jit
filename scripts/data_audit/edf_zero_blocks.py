"""Are the zero blocks in the EDF itself? Reads raw digital samples, no MNE.

For each named signal, prints the fraction of exactly-zero samples per
10-minute stretch of records, so gaps in the source file show directly.

Usage: python scripts/data_audit/edf_zero_blocks.py FILE.edf LABEL [LABEL ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from edf_header import header


def main():
    path, labels = sys.argv[1], sys.argv[2:]
    h = header(path)
    spr = [int(x) for x in h["signals"]["spr"]]
    offsets = np.concatenate([[0], np.cumsum(spr)])
    idx = {lab: h["signals"]["label"].index(lab) for lab in labels}
    raw = np.fromfile(path, dtype="<i2", offset=h["header_bytes"],
                      count=h["n_records"] * int(offsets[-1])).reshape(h["n_records"], int(offsets[-1]))
    per_block = max(1, int(round(600 / h["record_s"])))  # records per 10 min
    print(f"{os.path.basename(path)}: {h['n_records']} records x {h['record_s']:g} s")
    for lab, i in idx.items():
        x = raw[:, offsets[i]:offsets[i + 1]]
        zero = (x == 0).mean(axis=1)
        blocks = [zero[j:j + per_block].mean() for j in range(0, len(zero), per_block)]
        bar = "".join("#" if b > 0.9 else "+" if b > 0.1 else "." for b in blocks)
        print(f"  {lab:6s} zero fraction {float((x == 0).mean()):.2f} | per 10 min: {bar}")
        # values inside zero blocks exactly 0, or a constant digital value?
        flat_rec = (x.max(axis=1) == x.min(axis=1))
        if flat_rec.any():
            vals = np.unique(x[flat_rec, 0])[:5]
            print(f"         {int(flat_rec.sum())} fully constant records, constant values: {vals.tolist()}")


if __name__ == "__main__":
    main()
