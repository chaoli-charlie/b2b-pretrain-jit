"""Time the per-recording breathing preprocessing, cached vs computed.

The training throughput question is whether the dataloader can supply
micro_batch_size x ranks recordings per step. That depends almost entirely on
this function, so measure it directly rather than inferring from step times.
"""

from __future__ import annotations

import time

import numpy as np

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.datasets.aligned import BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import list_recordings, resolve_data_root

cfg = TrainConfig().update_from_yaml("configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
cfg.resolve()
root = resolve_data_root(cfg.data_root)

SAMPLE = 12
for site in ("shhs1", "I0002", "I0004", "S0001"):
    recordings = list_recordings(
        root, dataset_folder(site), cfg.breathing_channel, cfg.eeg_channel
    )[:SAMPLE]
    if not recordings:
        continue
    for label, cache in (("cache OFF", None), ("cache ON ", "/orcd/data/dinaktbi/001/b2b/breath_cache")):
        dataset = BreathEEGSpectrogramDataset(
            recordings,
            crop_len=cfg.crop_len,
            freq_bins=cfg.freq_bins,
            breath_fs=cfg.breath_fs,
            epoch_seconds=cfg.epoch_seconds,
            breathing_channel=cfg.breathing_channel,
            channel_augment=False,
            train=True,
            drop_short=False,
            breath_cache_dir=cache,
        )
        times = []
        for index in range(len(dataset)):
            start = time.perf_counter()
            dataset[index]
            times.append(time.perf_counter() - start)
        times = np.asarray(times)
        # 8 workers/rank x 4 ranks = 32 workers must supply 256 recordings/step
        per_step = 256 * times.mean() / 32
        print(
            f"{site:8s} {label}: mean={times.mean()*1000:7.1f} ms  "
            f"median={np.median(times)*1000:7.1f} ms  max={times.max()*1000:7.1f} ms  "
            f"=> {per_step:.3f} s/step of loader work  ({1/max(per_step,1e-9):.2f} steps/s ceiling)"
        )
