"""Check that a fold's train/val/test files are disjoint at the SUBJECT level.

`split_mode: explicit` trains on train.N.txt directly, so it no longer gets the
visit-expansion safety net that exclude-mode applies. If a subject appears in
train.N under one visit and in val.N or test.N under another, that is leakage
the allowlist would not catch -- so verify before relying on it.
"""

from __future__ import annotations

import argparse
from collections import defaultdict


def subject_key(dataset: str, uid: str) -> tuple[str, str]:
    """Collapse repeat visits of one subject onto a single key."""
    parts = uid.removesuffix(".npz").split("-")
    if dataset in ("shhs1", "shhs2"):
        return ("shhs", "-".join(parts[1:]))
    if dataset in ("mros1", "mros2"):
        return ("mros", "-".join([parts[0]] + parts[2:]))
    if dataset == "wsc":
        return ("wsc", "-".join([parts[0]] + parts[2:]))
    return (dataset, "-".join(parts))


def read(path: str) -> list[tuple[str, str]]:
    out = []
    try:
        handle = open(path)
    except FileNotFoundError:
        return out
    with handle:
        for line in handle:
            line = line.strip()
            if line:
                dataset, uid = line.split()[0].split("/")
                out.append((dataset, uid))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", default="/orcd/data/dinaktbi/001/b2b/vars_of_interest_8")
    parser.add_argument("--splits", default="allds/0,allds_w_hsp_4fold_v3/0")
    args = parser.parse_args()

    for var_split in args.splits.split(","):
        name, fold = var_split.split("/")
        print(f"=== {var_split} ===")
        subjects = {}
        for part in ("train", "val", "test"):
            entries = read(f"{args.split_root}/{name}/{part}.{fold}.txt")
            if not entries:
                print(f"  {part}: file absent")
                continue
            keys = {subject_key(d, u) for d, u in entries}
            subjects[part] = keys
            print(f"  {part:5s}: {len(entries):7d} recordings  {len(keys):7d} subjects")

        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if a in subjects and b in subjects:
                shared = subjects[a] & subjects[b]
                flag = "OK" if not shared else "LEAK"
                print(f"  {a:5s} n {b:5s}: {len(shared):6d} shared subjects  [{flag}]")
                if shared:
                    for key in sorted(shared)[:5]:
                        print(f"      e.g. {key}")
        print()


if __name__ == "__main__":
    main()
