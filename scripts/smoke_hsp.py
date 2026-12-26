"""Load a few HSP recordings end to end and sanity-check what comes out."""

from __future__ import annotations

import numpy as np

from b2b_jit.config import TrainConfig, dataset_folder
from b2b_jit.data import build_datasets, training_dataroots
from b2b_jit.datasets.aligned import BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import list_recordings, resolve_data_root
from b2b_jit.datasets.signal import ALIGNED_STATS

cfg = TrainConfig().update_from_yaml("configs/pretrain_hsp_explicit_lpips_corr_patch256.yaml")
cfg.resolve()
root = resolve_data_root(cfg.data_root)
print("training dataroots:", training_dataroots(cfg))

for site in ("I0002", "I0004", "S0001"):
    folder = dataset_folder(site)
    recordings = list_recordings(root, folder, cfg.breathing_channel, cfg.eeg_channel)
    print(f"\n=== {site} (folder {folder}) : {len(recordings)} paired recordings ===")
    print(f"  aligned stats: {ALIGNED_STATS[site]}")
    dataset = BreathEEGSpectrogramDataset(
        recordings[:3],
        crop_len=cfg.crop_len,
        freq_bins=cfg.freq_bins,
        breath_fs=cfg.breath_fs,
        epoch_seconds=cfg.epoch_seconds,
        breathing_channel=cfg.breathing_channel,
        channel_augment=False,
        train=False,
        drop_short=False,
        breath_cache_dir=None,
    )
    for index in range(len(dataset)):
        item = dataset[index]
        eeg, breath = item["eeg"], item["breath"]
        print(
            f"  [{item['uid'][:28]:28s}] eeg{tuple(eeg.shape)} "
            f"range=[{eeg.min():+.2f},{eeg.max():+.2f}] mean={eeg.mean():+.3f} "
            f"| breath{tuple(breath.shape)} std={breath.std():.3f} "
            f"| valid_epochs={item['valid_epochs']}"
        )
        assert np.isfinite(eeg).all() and np.isfinite(breath).all(), "non-finite values"
        assert -1.01 <= eeg.min() and eeg.max() <= 1.01, "eeg outside [-1,1]"

print("\n=== full dataset assembly ===")
train, val = build_datasets(cfg)
print(f"train windows={len(train)}  val windows={len(val)}")
steps_per_epoch = len(train) // (cfg.micro_batch_size * 4)
print(
    f"steps/epoch at global batch 256 = {steps_per_epoch}; "
    f"num_steps={cfg.num_steps} is {cfg.num_steps / max(steps_per_epoch, 1):.1f} epochs"
)
