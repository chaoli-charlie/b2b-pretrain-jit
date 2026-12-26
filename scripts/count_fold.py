"""Report the train/val recording counts b2b-jit's loader yields for each fold.

Useful before switching `var_split`: the split files list recordings that may
not exist on this cluster, so the listed size and the trainable size differ.
"""

from __future__ import annotations

import argparse

from b2b_jit.config import TrainConfig
from b2b_jit.data import training_dataroots
from b2b_jit.datasets.paths import list_recordings, load_fold, resolve_data_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_all_lpips_corr_patch256.yaml")
    parser.add_argument("--splits", default="allds/0,allds_w_hsp_4fold_v3/0")
    args = parser.parse_args()

    for var_split in args.splits.split(","):
        cfg = TrainConfig().update_from_yaml(args.config)
        cfg.update_from_mapping({"var_split": var_split})
        cfg.resolve()
        root = resolve_data_root(cfg.data_root)
        exclude, test_entries = load_fold(cfg.split_root, cfg.var_split)

        per_dataset: dict[str, int] = {}
        for dataroot in training_dataroots(cfg):
            recordings = list_recordings(
                root, dataroot, cfg.breathing_channel, cfg.eeg_channel,
                exclude=exclude or None,
            )
            if recordings:
                per_dataset[dataroot] = len(recordings)

        by_dataset: dict[str, set[str]] = {}
        for entry in test_entries:
            dataset, name = entry.split("/")
            by_dataset.setdefault(f"{dataset}_new", set()).add(name)
        n_val = 0
        for dataroot, names in by_dataset.items():
            try:
                recordings = list_recordings(
                    root, dataroot, cfg.breathing_channel, cfg.eeg_channel
                )
            except Exception:
                continue
            n_val += sum(1 for r in recordings if f"{r.uid}.npz" in names)

        print(f"{var_split:26s} train={sum(per_dataset.values()):6d}  val={n_val:6d}  "
              f"exclude={len(exclude)}")
        ordered = dict(sorted(per_dataset.items(), key=lambda kv: -kv[1]))
        print(f"  per-dataset train: {ordered}")


if __name__ == "__main__":
    main()
