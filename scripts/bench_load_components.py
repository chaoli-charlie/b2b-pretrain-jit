"""Break the per-recording load cost into its parts.

Training is data-bound at this corpus size, so the question is which read or
transform dominates: the EEG spectrogram, the breathing trace, the stage file,
or the preprocessing.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import zoom

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.datasets.paths import list_recordings, resolve_data_root
from b2b_jit.datasets.signal import preprocess_breathing

cfg = TrainConfig().update_from_yaml("configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
cfg.resolve()
root = resolve_data_root(cfg.data_root)
N = 10

print(f"{'dataset':9s}{'eeg_load':>11s}{'eeg_MB':>9s}{'breath_load':>13s}"
      f"{'br_MB':>8s}{'stage':>8s}{'preprocess':>12s}{'total':>9s}")
for site in ("shhs1", "I0002", "I0004", "S0001", "nchsdb"):
    recordings = list_recordings(
        root, dataset_folder(site), cfg.breathing_channel, cfg.eeg_channel
    )[:N]
    if not recordings:
        continue
    acc = dict(eeg=0.0, breath=0.0, stage=0.0, prep=0.0)
    eeg_mb = br_mb = 0.0
    for recording in recordings:
        t = time.perf_counter()
        with np.load(recording.eeg_path) as handle:
            spec = handle["data"]
        acc["eeg"] += time.perf_counter() - t
        eeg_mb += spec.nbytes / 1e6

        breath_path = recording.breath_path(cfg.breathing_channel)
        t = time.perf_counter()
        with np.load(breath_path) as handle:
            br, fs = handle["data"], float(handle["fs"])
        acc["breath"] += time.perf_counter() - t
        br_mb += br.nbytes / 1e6

        t = time.perf_counter()
        try:
            with np.load(recording.stage_path) as handle:
                handle["data"]
        except Exception:
            pass
        acc["stage"] += time.perf_counter() - t

        t = time.perf_counter()
        if fs != cfg.breath_fs:
            br = zoom(br, cfg.breath_fs / fs)
        preprocess_breathing(br, cfg.breath_fs)
        acc["prep"] += time.perf_counter() - t

    n = len(recordings)
    total = sum(acc.values()) / n
    print(
        f"{site:9s}{acc['eeg']/n*1000:10.1f}m{eeg_mb/n:8.1f}"
        f"{acc['breath']/n*1000:12.1f}m{br_mb/n:7.1f}"
        f"{acc['stage']/n*1000:7.1f}m{acc['prep']/n*1000:11.1f}m{total*1000:8.1f}m"
    )
