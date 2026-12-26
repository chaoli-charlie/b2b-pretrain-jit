"""Account for every entry in a fold's train file: trained on, or lost how.

The split files list recordings that may not exist on this cluster and may sit
in datasets the config holds out, so the line count of train.<fold>.txt is not
the training-set size. This prints the full reconciliation.
"""

from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path

from b2b_jit.config import DATASET_CHANNELS, TrainConfig, dataset_folder
from b2b_jit.data import training_dataroots
from b2b_jit.datasets.paths import resolve_data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
    parser.add_argument("--part", default="train")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.resolve()
    root = resolve_data_root(cfg.data_root)
    name, fold = cfg.var_split.split("/")
    path = Path(cfg.split_root) / name / f"{args.part}.{fold}.txt"

    entries = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                dataset, uid = line.split()[0].split("/")
                entries.append((dataset, uid if uid.endswith(".npz") else uid + ".npz"))

    trainable_roots = set(training_dataroots(cfg))
    listings: dict[tuple[str, str], set[str]] = {}

    def files(dataset: str, channel: str) -> set[str]:
        key = (dataset, channel)
        if key not in listings:
            directory = root / dataset_folder(dataset) / channel
            try:
                listings[key] = {p.name for p in directory.glob("*.npz")}
            except (FileNotFoundError, NotADirectoryError):
                listings[key] = set()
        return listings[key]

    reasons: collections.Counter[str] = collections.Counter()
    lost_by_dataset: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )

    for dataset, uid in entries:
        dataset_dir = root / dataset_folder(dataset)
        if not dataset_dir.is_dir():
            reason = "dataset absent from this cluster"
        elif dataset_folder(dataset) not in trainable_roots:
            # Two different config causes, needing two different fixes: a
            # dataset can be registered in DATASET_CHANNELS but listed in
            # held_out_datasets, or simply never registered at all.
            if dataset not in DATASET_CHANNELS:
                reason = "not registered in DATASET_CHANNELS (config)"
            else:
                reason = "listed in held_out_datasets (config)"
        elif uid not in files(dataset, cfg.breathing_channel):
            others = [
                c for c in DATASET_CHANNELS.get(dataset, []) if uid in files(dataset, c)
            ]
            reason = (
                f"no {cfg.breathing_channel} (has {others[0]})"
                if others
                else "no breathing file"
            )
        elif uid not in files(dataset, cfg.eeg_channel):
            reason = f"no {cfg.eeg_channel}"
        else:
            reason = "TRAINED ON"
        reasons[reason] += 1
        if reason != "TRAINED ON":
            lost_by_dataset[dataset][reason] += 1

    print(f"fold file : {path}")
    print(f"lines     : {len(entries)}\n")
    width = max(len(r) for r in reasons)
    for reason, count in reasons.most_common():
        print(f"  {reason:<{width}}  {count:7d}  ({100 * count / len(entries):5.1f}%)")

    print("\nlost entries by dataset:")
    ordered = sorted(lost_by_dataset.items(), key=lambda kv: -sum(kv[1].values()))
    for dataset, breakdown in ordered:
        total = sum(breakdown.values())
        detail = ", ".join(f"{r} x{c}" for r, c in breakdown.most_common())
        print(f"  {dataset:<10} {total:7d}   {detail}")

    for label in ("listed in held_out_datasets (config)",
                  "not registered in DATASET_CHANNELS (config)"):
        count = reasons.get(label, 0)
        if count:
            print(f"\nrecoverable by config -- {label}: {count}")
    total_recoverable = sum(c for r, c in reasons.items() if "(config)" in r)
    print(f"recoverable by config in total: {total_recoverable}  "
          f"=> training set would be {reasons['TRAINED ON'] + total_recoverable}")


if __name__ == "__main__":
    main()
