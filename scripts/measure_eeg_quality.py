"""Do bad EEG epochs separate from good ones, and are they independent of bad breathing?

Candidate per-epoch features, computed on the raw dB spectrogram (before the
per-dataset normalisation and the [-20, 30] clip, which destroy the extremes):

  level : broadband mean over 1-32 Hz, as a robust z-score against the
          recording's own median/MAD. Catches a dead electrode (very low) and
          amplifier saturation (very high) in one number.
  tilt  : mean(1-8 Hz) - mean(16-32 Hz) in dB. Real EEG is steeply 1/f, so this
          is large and positive; white noise, a floating electrode or EMG is
          flat or inverted while total power can look perfectly normal.

Also reports the overlap between EEG-bad and breathing-bad epochs, to test the
premise that the two are independent.
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.ndimage import zoom

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.datasets.paths import list_recordings, resolve_data_root
from b2b_jit.datasets.signal import flat_token_mask, preprocess_breathing_with_motion

FMAX = 32.0


def band(spec: np.ndarray, lo_hz: float, hi_hz: float) -> np.ndarray:
    bins = spec.shape[0]
    lo = int(round(lo_hz / FMAX * bins))
    hi = int(round(hi_hz / FMAX * bins))
    return spec[lo:hi].mean(axis=0)


def robust_z(values: np.ndarray) -> np.ndarray:
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return (values - median) / (1.4826 * mad + 1e-6)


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
        f"{'dataset':9s}{'tilt dB (p1/p5/med)':>24s}{'|z|>4':>8s}{'tilt<3dB':>10s}"
        f"{'either':>8s}{'br flat':>9s}{'both':>7s}{'expected':>10s}"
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

        tilts, z_bad, tilt_bad, either, br_bad, both, total = [], 0, 0, 0, 0, 0, 0
        for recording in recordings:
            try:
                with np.load(recording.eeg_path) as handle:
                    spec = np.asarray(handle["data"], dtype=np.float32)
                with np.load(recording.breath_path(cfg.breathing_channel)) as handle:
                    br, fs = handle["data"], float(handle["fs"])
            except Exception:
                continue
            if spec.shape[0] != cfg.freq_bins or spec.shape[1] < 8:
                continue

            level = band(spec, 1.0, 32.0)
            tilt = band(spec, 1.0, 8.0) - band(spec, 16.0, 32.0)
            z = np.abs(robust_z(level))
            eeg_bad = (z > 4.0) | (tilt < 3.0)

            if fs != cfg.breath_fs:
                br = zoom(br, cfg.breath_fs / fs)
            signal, _ = preprocess_breathing_with_motion(np.asarray(br), cfg.breath_fs)
            tokens = min(len(signal) // span, spec.shape[1] // cfg.breath_patch_epochs)
            if tokens < 4:
                continue
            usable = flat_token_mask(
                signal[: tokens * span], span, tokens,
                cfg.flat_rel_threshold, cfg.flat_abs_threshold,
            )
            # one breathing token spans breath_patch_epochs EEG columns
            br_flat = np.repeat(~usable, cfg.breath_patch_epochs)
            n = min(len(br_flat), len(eeg_bad))
            eeg_bad, br_flat = eeg_bad[:n], br_flat[:n]

            tilts.append(tilt[:n])
            z_bad += int((z[:n] > 4.0).sum())
            tilt_bad += int((tilt[:n] < 3.0).sum())
            either += int(eeg_bad.sum())
            br_bad += int(br_flat.sum())
            both += int((eeg_bad & br_flat).sum())
            total += n

        if not total:
            continue
        tilt_all = np.concatenate(tilts)
        # if the two were independent, P(both) = P(eeg) * P(br)
        expected = (either / total) * (br_bad / total) * total
        print(
            f"{name:9s}{np.percentile(tilt_all,1):>8.1f}{np.percentile(tilt_all,5):>7.1f}"
            f"{np.median(tilt_all):>8.1f}{100*z_bad/total:>7.2f}%{100*tilt_bad/total:>9.2f}%"
            f"{100*either/total:>7.2f}%{100*br_bad/total:>8.2f}%{100*both/total:>6.2f}%"
            f"{100*expected/total:>9.2f}%"
        )


if __name__ == "__main__":
    main()
