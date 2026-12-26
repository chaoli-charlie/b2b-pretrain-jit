"""Use sleep stage as a prior: is an epoch extreme FOR ITS STAGE?

Comparing an epoch against its whole recording conflates artefact with
physiology -- deep sleep is genuinely loud, wake genuinely noisy, so plain
z-scores flagged 6-17% of epochs and were really measuring stage. Scoring
within stage removes that by construction.

Validation cannot lean on the stage mix any more (within-stage scoring balances
it automatically). Instead we check agreement with the saturation rule, which
is independently trusted: a good detector should recover most railed epochs and
add a plausible extra set, not miss them.

Stage label semantics are irrelevant here -- NSRR uses 5 for REM, HSP uses 4 --
because epochs are only ever compared to others carrying the same integer.
"""

from __future__ import annotations

import argparse
import collections

import numpy as np

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.datasets.paths import list_recordings, resolve_data_root
from b2b_jit.datasets.signal import ALIGNED_STATS, EEG_DB_MAX, EEG_DB_MIN, TARGET_MEAN, TARGET_STD

FMAX = 32.0


def aligned_db(spec, dataset):
    stats = ALIGNED_STATS.get(dataset)
    if stats is None:
        return spec
    return (spec - stats["mean"]) / stats["std"] * TARGET_STD + TARGET_MEAN


def band(spec, lo_hz, hi_hz):
    bins = spec.shape[0]
    return spec[int(round(lo_hz / FMAX * bins)) : int(round(hi_hz / FMAX * bins))].mean(axis=0)


def robust_z(values):
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return (values - median) / (1.4826 * mad + 1e-6)


def stage_conditional_z(feature, stage, min_count):
    """Robust z within each stage; pooled fallback for thin strata."""
    z = robust_z(feature)
    for value in np.unique(stage):
        idx = np.flatnonzero(stage == value)
        if len(idx) >= min_count:
            z[idx] = robust_z(feature[idx])
    return z


def load_stage(recording, n_epochs):
    try:
        with np.load(recording.stage_path) as handle:
            fs = handle["fs"]
            stage = handle["data"][::30] if fs == 1 else handle["data"]
        stage = np.asarray(stage).astype(int)
    except Exception:
        return None
    if len(stage) < n_epochs:
        stage = np.pad(stage, (0, n_epochs - len(stage)), constant_values=-1)
    return stage[:n_epochs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
    parser.add_argument("--per-dataset", type=int, default=30)
    parser.add_argument("--datasets", default="shhs1,mros1,nchsdb,stages,I0002,I0006,S0001")
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument("--thresholds", default="4,5,6")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.resolve()
    root = resolve_data_root(cfg.data_root)
    thresholds = [float(t) for t in args.thresholds.split(",")]

    for name in args.datasets.split(","):
        try:
            recordings = list_recordings(
                root, dataset_folder(name), cfg.breathing_channel, cfg.eeg_channel
            )[: args.per_dataset]
        except FileNotFoundError:
            continue
        if not recordings:
            continue

        total = 0
        rail_total = 0
        hit = {t: 0 for t in thresholds}
        rail_caught = {t: 0 for t in thresholds}
        per_stage = {t: collections.Counter() for t in thresholds}
        stage_counts: collections.Counter = collections.Counter()
        no_stage = 0

        for recording in recordings:
            try:
                with np.load(recording.eeg_path) as handle:
                    spec = np.asarray(handle["data"], dtype=np.float32)
            except Exception:
                continue
            if spec.shape[0] != cfg.freq_bins or spec.shape[1] < 32:
                continue
            stage = load_stage(recording, spec.shape[1])
            if stage is None:
                no_stage += 1
                continue

            db = aligned_db(spec, recording.dataset)
            level = band(db, 1.0, 32.0)
            tilt = band(db, 1.0, 8.0) - band(db, 16.0, 32.0)
            railed = ((db <= EEG_DB_MIN) | (db >= EEG_DB_MAX)).mean(axis=0) > 0.5

            z_level = stage_conditional_z(level, stage, args.min_count)
            z_tilt = stage_conditional_z(tilt, stage, args.min_count)
            worst = np.maximum(np.abs(z_level), np.abs(z_tilt))

            total += spec.shape[1]
            rail_total += int(railed.sum())
            stage_counts.update(stage.tolist())
            for t in thresholds:
                bad = worst > t
                hit[t] += int(bad.sum())
                rail_caught[t] += int((bad & railed).sum())
                per_stage[t].update(stage[bad].tolist())

        if not total:
            continue
        print(f"\n=== {name} ===  epochs={total}  railed={100*rail_total/total:.2f}%"
              f"  (skipped {no_stage} recordings with no stage)")
        for t in thresholds:
            recall = 100 * rail_caught[t] / max(rail_total, 1)
            rates = []
            for st, count in sorted(stage_counts.items()):
                if count < total * 0.02:
                    continue
                rates.append(f"s{st}:{100*per_stage[t][st]/count:.1f}%")
            print(
                f"  |z|>{t:.0f}: flags {100*hit[t]/total:5.2f}% of epochs | "
                f"catches {recall:5.1f}% of railed | per-stage {' '.join(rates)}"
            )


if __name__ == "__main__":
    main()
