"""Can dead / saturated EEG epochs be flagged without eating real physiology?

Two criteria that physiology cannot produce, unlike the level and tilt features
that turned out to be confounded with sleep stage:

  spec_flat : std ACROSS frequency bins, in dB. Real EEG is always 1/f, so this
              is large; a constant or digitally-zero signal gives ~0.
  rail      : fraction of bins pinned at the [-20, 30] dB bounds after the
              per-dataset alignment. Saturation or a dead floor, not biology.

The load-bearing check is the stage composition of what gets flagged. A clean
detector flags epochs spread across stages, or concentrated in unscored ones.
A detector that piles up in one stage is eating physiology -- deep sleep is
stable and high-amplitude, wake is noisy, and both are real.
"""

from __future__ import annotations

import argparse
import collections

import numpy as np

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.datasets.paths import list_recordings, resolve_data_root
from b2b_jit.datasets.signal import (
    ALIGNED_STATS,
    EEG_DB_MAX,
    EEG_DB_MIN,
    TARGET_MEAN,
    TARGET_STD,
)


def aligned_db(spec: np.ndarray, dataset: str) -> np.ndarray:
    """Per-dataset alignment WITHOUT the clip, so the rails stay visible."""
    stats = ALIGNED_STATS.get(dataset)
    if stats is None:
        return spec
    return (spec - stats["mean"]) / stats["std"] * TARGET_STD + TARGET_MEAN


def load_stage(recording, n_epochs: int) -> np.ndarray:
    try:
        with np.load(recording.stage_path) as handle:
            fs = handle["fs"]
            stage = handle["data"][::30] if fs == 1 else handle["data"]
        stage = np.asarray(stage).astype(int)
    except Exception:
        return np.full(n_epochs, -1, dtype=int)
    if len(stage) < n_epochs:
        stage = np.pad(stage, (0, n_epochs - len(stage)), constant_values=-1)
    return stage[:n_epochs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
    parser.add_argument("--per-dataset", type=int, default=30)
    parser.add_argument("--datasets", default="shhs1,mros1,nchsdb,stages,I0002,I0006,S0001")
    parser.add_argument("--flat-db", type=float, default=1.0)
    parser.add_argument("--rail-frac", type=float, default=0.5)
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.resolve()
    root = resolve_data_root(cfg.data_root)

    for name in args.datasets.split(","):
        try:
            recordings = list_recordings(
                root, dataset_folder(name), cfg.breathing_channel, cfg.eeg_channel
            )[: args.per_dataset]
        except FileNotFoundError:
            continue
        if not recordings:
            continue

        flats, flagged_flat, flagged_rail, total = [], 0, 0, 0
        stage_all: collections.Counter = collections.Counter()
        stage_flagged: collections.Counter = collections.Counter()
        flagged_flat_values, kept_flat_values = [], []

        for recording in recordings:
            try:
                with np.load(recording.eeg_path) as handle:
                    spec = np.asarray(handle["data"], dtype=np.float32)
            except Exception:
                continue
            if spec.shape[0] != cfg.freq_bins or spec.shape[1] < 8:
                continue
            db = aligned_db(spec, recording.dataset)
            spec_flat = db.std(axis=0)
            rail = ((db <= EEG_DB_MIN) | (db >= EEG_DB_MAX)).mean(axis=0)

            is_flat = spec_flat < args.flat_db
            is_rail = rail > args.rail_frac
            bad = is_flat | is_rail

            stage = load_stage(recording, spec.shape[1])
            flats.append(spec_flat)
            flagged_flat += int(is_flat.sum())
            flagged_rail += int(is_rail.sum())
            total += spec.shape[1]
            stage_all.update(stage.tolist())
            stage_flagged.update(stage[bad].tolist())
            flagged_flat_values.extend(spec_flat[bad].tolist())
            kept_flat_values.extend(spec_flat[~bad].tolist())

        if not total:
            continue
        allf = np.concatenate(flats)
        fv = np.asarray(flagged_flat_values) if flagged_flat_values else np.zeros(1)
        kv = np.asarray(kept_flat_values) if kept_flat_values else np.zeros(1)
        n_bad = flagged_flat + flagged_rail

        print(f"\n=== {name} ===  epochs={total}")
        print(
            f"  spec_flat dB: p0.1={np.percentile(allf,0.1):.3f} "
            f"p1={np.percentile(allf,1):.3f} p5={np.percentile(allf,5):.2f} "
            f"med={np.median(allf):.2f}"
        )
        print(
            f"  flagged: flat={100*flagged_flat/total:.3f}%  "
            f"rail={100*flagged_rail/total:.3f}%"
        )
        print(
            f"  separation: flagged p95={np.percentile(fv,95):.3f}  "
            f"kept p5={np.percentile(kv,5):.3f}"
        )
        if n_bad:
            share = []
            for st, count in sorted(stage_all.items()):
                if count < total * 0.01:
                    continue
                flagged_here = stage_flagged.get(st, 0)
                share.append(
                    f"stage{st}: {100*count/total:.0f}% of all, "
                    f"{100*flagged_here/max(sum(stage_flagged.values()),1):.0f}% of flagged"
                )
            print("  stage mix: " + " | ".join(share))


if __name__ == "__main__":
    main()
