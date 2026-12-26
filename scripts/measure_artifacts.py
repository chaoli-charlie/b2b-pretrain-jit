"""How much of the corpus is actually corrupted?

Masking is only worth building if the flagged fraction is material, and it is
only safe if the flagged regions are not systematically the interesting ones.
This reports, per dataset:

  * breathing: the motion mask `detect_motion_iterative` already computes and
    `preprocess_breathing` discards, as a fraction of samples and of
    breath-token slots (breath_patch_epochs at a time).
  * EEG: the fraction of spectrogram pixels sitting on the dB clip bounds,
    which is a cheap proxy for saturation -- there is no real EEG quality
    detector in the pipeline yet.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.ndimage import zoom

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.datasets.paths import list_recordings, resolve_data_root
from b2b_jit.datasets.signal import (
    EEG_DB_MAX,
    EEG_DB_MIN,
    detect_motion_iterative,
    signal_normalize,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
    parser.add_argument("--per-dataset", type=int, default=25)
    parser.add_argument(
        "--datasets", default="shhs1,mros1,nchsdb,stages,I0002,I0004,S0001,sleepfm"
    )
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.resolve()
    root = resolve_data_root(cfg.data_root)
    samples_per_token = cfg.breath_patch_epochs * cfg.epoch_seconds * cfg.breath_fs

    print(
        f"{'dataset':10s}{'n':>4s}{'br motion %':>13s}{'tok flagged %':>15s}"
        f"{'worst rec %':>13s}{'eeg clip %':>12s}{'eeg lo/hi':>14s}"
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

        motion_fracs, token_fracs, clip_fracs, lo_fracs, hi_fracs = [], [], [], [], []
        for recording in recordings:
            breath_path = recording.breath_path(cfg.breathing_channel)
            try:
                with np.load(breath_path) as handle:
                    br, fs = handle["data"], float(handle["fs"])
                with np.load(recording.eeg_path) as handle:
                    spec = handle["data"]
            except Exception:
                continue
            if fs != cfg.breath_fs:
                br = zoom(br, cfg.breath_fs / fs)
            _, _, motion = detect_motion_iterative(np.asarray(br), cfg.breath_fs)
            motion = np.asarray(motion).astype(bool)
            motion_fracs.append(motion.mean())

            usable = (len(motion) // samples_per_token) * samples_per_token
            if usable:
                per_token = motion[:usable].reshape(-1, samples_per_token).mean(axis=1)
                # A token counts as flagged when most of its span is artefact.
                token_fracs.append((per_token > 0.5).mean())

            spec = np.asarray(spec, dtype=np.float32)
            lo = float((spec <= EEG_DB_MIN).mean())
            hi = float((spec >= EEG_DB_MAX).mean())
            lo_fracs.append(lo)
            hi_fracs.append(hi)
            clip_fracs.append(lo + hi)

        if not motion_fracs:
            continue
        print(
            f"{name:10s}{len(motion_fracs):>4d}"
            f"{100 * np.mean(motion_fracs):>12.2f}%"
            f"{100 * np.mean(token_fracs):>14.2f}%"
            f"{100 * np.max(motion_fracs):>12.1f}%"
            f"{100 * np.mean(clip_fracs):>11.2f}%"
            f"{100 * np.mean(lo_fracs):>7.2f}/{100 * np.mean(hi_fracs):<6.2f}"
        )


if __name__ == "__main__":
    main()
