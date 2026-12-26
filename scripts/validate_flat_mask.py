"""Validate flat_token_mask against real recordings, not synthetic ones.

Unit tests prove the arithmetic; they cannot prove the thresholds are right for
this data. This runs the shipped function over the datasets where flat signal
was measured to concentrate, and checks three things:

  1. what it flags, as a fraction, per dataset and for the worst recordings;
  2. that flagged tokens really are low-amplitude and unflagged ones are not
     (if the two std distributions overlap, the threshold is wrong);
  3. whether the gap between the relative and absolute thresholds is occupied
     -- a window >50% flat at a level ABOVE abs_threshold escapes both tests.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.ndimage import zoom

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.datasets.paths import list_recordings, resolve_data_root
from b2b_jit.datasets.signal import flat_token_mask, preprocess_breathing_with_motion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
    parser.add_argument("--per-dataset", type=int, default=40)
    parser.add_argument("--datasets", default="nchsdb,I0002,I0004,S0001,shhs1,mros1")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.resolve()
    root = resolve_data_root(cfg.data_root)
    span = cfg.breath_patch_epochs * cfg.epoch_seconds * cfg.breath_fs
    tokens = cfg.crop_len // cfg.breath_patch_epochs
    window_samples = tokens * span

    print(
        f"{'dataset':9s}{'flagged':>9s}{'worst':>8s}{'std flagged':>26s}"
        f"{'std kept':>24s}{'gap windows':>13s}"
    )
    for name in args.datasets.split(","):
        try:
            recordings = list_recordings(
                root, dataset_folder(name), cfg.breathing_channel, cfg.eeg_channel
            )[: args.per_dataset]
        except FileNotFoundError:
            continue
        if not recordings:
            continue

        fracs, flagged_stds, kept_stds, gap_windows, total_windows = [], [], [], 0, 0
        for recording in recordings:
            try:
                with np.load(recording.breath_path(cfg.breathing_channel)) as handle:
                    br, fs = handle["data"], float(handle["fs"])
            except Exception:
                continue
            if fs != cfg.breath_fs:
                br = zoom(br, cfg.breath_fs / fs)
            signal, _ = preprocess_breathing_with_motion(np.asarray(br), cfg.breath_fs)
            n_windows = max(1, len(signal) // window_samples)
            for w in range(n_windows):
                chunk = signal[w * window_samples : (w + 1) * window_samples]
                if len(chunk) < window_samples:
                    break
                total_windows += 1
                usable = flat_token_mask(
                    chunk, span, tokens, cfg.flat_rel_threshold, cfg.flat_abs_threshold
                )
                per_token = chunk.reshape(tokens, span).std(axis=1)
                fracs.append(float((~usable).mean()))
                flagged_stds.extend(per_token[~usable].tolist())
                kept_stds.extend(per_token[usable].tolist())
                # the hole: mostly-flat window sitting above the absolute floor
                median = float(np.median(per_token))
                if (~usable).mean() < 0.5 and (per_token < 0.3 * median).mean() > 0.5:
                    gap_windows += 1

        if not fracs:
            continue
        f = np.asarray(flagged_stds) if flagged_stds else np.zeros(1)
        k = np.asarray(kept_stds) if kept_stds else np.zeros(1)
        print(
            f"{name:9s}{100*np.mean(fracs):>8.2f}%{100*np.max(fracs):>7.1f}%"
            f"   med={np.median(f):<8.4f} p95={np.percentile(f,95):<8.4f}"
            f"   med={np.median(k):<7.3f} p5={np.percentile(k,5):<7.3f}"
            f"{gap_windows:>8d}/{total_windows}"
        )


if __name__ == "__main__":
    main()
