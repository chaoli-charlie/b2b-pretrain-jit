"""Is there a flat-signal failure mode the motion detector cannot see?

detect_motion_iterative flags LARGE amplitude excursions. A belt that comes
loose gives the opposite: a low-variance trace that reads as clean. This
measures, per breath-token span, how much of the corpus looks dead rather than
noisy -- and how much overlap there is with what the motion mask already flags.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.ndimage import zoom

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.datasets.paths import list_recordings, resolve_data_root
from b2b_jit.datasets.signal import motion_to_token_mask, preprocess_breathing_with_motion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
    parser.add_argument("--per-dataset", type=int, default=25)
    parser.add_argument("--datasets", default="shhs1,mros1,nchsdb,stages,I0002,I0004,S0001")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.resolve()
    root = resolve_data_root(cfg.data_root)
    span = cfg.breath_patch_epochs * cfg.epoch_seconds * cfg.breath_fs

    print(
        f"{'dataset':9s}{'flat<0.05':>11s}{'flat<0.15':>11s}{'motion':>9s}"
        f"{'both':>8s}{'flat only':>11s}{'worst rec flat':>16s}"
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
        f05, f15, mot, both, flat_only, worst = [], [], [], [], [], []
        for recording in recordings:
            try:
                with np.load(recording.breath_path(cfg.breathing_channel)) as handle:
                    br, fs = handle["data"], float(handle["fs"])
            except Exception:
                continue
            if fs != cfg.breath_fs:
                br = zoom(br, cfg.breath_fs / fs)
            signal, motion = preprocess_breathing_with_motion(np.asarray(br), cfg.breath_fs)
            tokens = len(signal) // span
            if tokens < 4:
                continue
            per_token_std = signal[: tokens * span].reshape(tokens, span).std(axis=1)
            usable = motion_to_token_mask(motion, span, tokens, 0.5)
            flagged = ~usable
            # "flat" relative to the recording's own scale
            scale = np.median(per_token_std)
            dead_05 = per_token_std < 0.05 * max(scale, 1e-6)
            dead_15 = per_token_std < 0.15 * max(scale, 1e-6)
            f05.append(dead_05.mean())
            f15.append(dead_15.mean())
            mot.append(flagged.mean())
            both.append((dead_15 & flagged).mean())
            flat_only.append((dead_15 & ~flagged).mean())
            worst.append(dead_15.mean())
        if not f05:
            continue
        print(
            f"{name:9s}{100*np.mean(f05):>10.2f}%{100*np.mean(f15):>10.2f}%"
            f"{100*np.mean(mot):>8.2f}%{100*np.mean(both):>7.2f}%"
            f"{100*np.mean(flat_only):>10.2f}%{100*np.max(worst):>15.1f}%"
        )


if __name__ == "__main__":
    main()
