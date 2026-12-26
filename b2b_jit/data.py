"""Dataset assembly and loaders."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler, Sampler

from .config import DATASET_CHANNELS, TrainConfig, dataset_folder
from .datasets.aligned import BreathEEGSpectrogramDataset
from .datasets.paths import (
    carve_subject_holdout,
    list_recordings,
    load_fold,
    load_split_part,
    resolve_data_root,
)
from .utils import is_dist, rank, world_size


def training_dataroots(cfg: TrainConfig) -> list[str]:
    if not cfg.use_all_data:
        return [cfg.dataroot]
    held_out = set(cfg.held_out_datasets)
    return [
        dataset_folder(name)
        for name in DATASET_CHANNELS
        if dataset_folder(name) not in held_out and name not in held_out
    ]


def validation_dataroot(cfg: TrainConfig) -> str:
    if cfg.val_dataroot:
        return cfg.val_dataroot
    if cfg.use_all_data:
        if not cfg.held_out_datasets:
            raise RuntimeError(
                "use_all_data with no held_out_datasets requires val_dataroot"
            )
        return cfg.held_out_datasets[0]
    return "shhs2_new"


def _augment_channels(dataroot: str) -> tuple[str, ...]:
    return tuple(DATASET_CHANNELS.get(dataroot.removesuffix("_new"), ["abdominal"]))


def build_datasets(cfg: TrainConfig) -> tuple[ConcatDataset, BreathEEGSpectrogramDataset]:
    """Build the training and validation datasets.

    Two fold protocols, chosen by ``split_mode``:

    ``exclude`` (b2b's behaviour)
        Enumerate every recording in the training datasets and drop the fold's
        test entries, visit-expanded. Validation is those test entries. Note
        that anything not named in ``test.<fold>.txt`` is trained on, including
        ``val.<fold>.txt``.

    ``explicit``
        Train on ``train.<fold>.txt`` as an allowlist. Validation comes from
        ``val_split_part``: a subject-level slice carved out of the training
        entries (``holdout``, the default), or a fold file scored directly.
        ``holdout`` exists because the ``allds_w_hsp_4fold`` variants ship
        ``val.<fold>.txt`` as a byte-identical copy of ``test.<fold>.txt``, so
        selecting on "val" there would select on the probe's test set.

    Without ``var_split``, validation comes from a held-out dataset.
    """
    root = resolve_data_root(cfg.data_root)
    exclude: set[str] = set()
    test_entries: set[str] = set()
    keep_by_dataset: dict[str, set[str]] | None = None

    if cfg.split_mode == "explicit":
        train_entries = load_split_part(cfg.split_root, cfg.var_split, "train")
        # Restrict to the datasets we actually train on before carving, so the
        # selection set is a sample of the training distribution rather than of
        # the split file. held_out_datasets (wsc, mesa, cfs, sof, bwh) never
        # reach training, so 90% of their entries would otherwise be dropped
        # silently while 10% landed in validation.
        trainable = set(training_dataroots(cfg))
        train_entries = {
            entry
            for entry in train_entries
            if dataset_folder(entry.split("/")[0]) in trainable
        }
        if cfg.val_split_part == "holdout":
            train_entries, val_entries = carve_subject_holdout(
                train_entries, cfg.holdout_frac, cfg.holdout_seed
            )
        else:
            val_entries = load_split_part(
                cfg.split_root, cfg.var_split, cfg.val_split_part
            )
        keep_by_dataset = {}
        for entry in train_entries:
            dataset, name = entry.split("/")
            keep_by_dataset.setdefault(dataset_folder(dataset), set()).add(name)
        test_entries = val_entries
    elif cfg.var_split:
        exclude, test_entries = load_fold(cfg.split_root, cfg.var_split)

    train_parts = []
    for dataroot in training_dataroots(cfg):
        if keep_by_dataset is not None and dataroot not in keep_by_dataset:
            continue
        recordings = list_recordings(
            root,
            dataroot,
            cfg.breathing_channel,
            cfg.eeg_channel,
            keep=keep_by_dataset[dataroot] if keep_by_dataset is not None else None,
            exclude=exclude or None,
            ecg_channel=cfg.ecg_channel or None,
            v2_root=Path(cfg.v2_data_root) if cfg.v2_data_root else None,
        )
        if not recordings:
            continue
        train_parts.append(
            BreathEEGSpectrogramDataset(
                recordings,
                crop_len=cfg.crop_len,
                freq_bins=cfg.freq_bins,
                breath_fs=cfg.breath_fs,
                epoch_seconds=cfg.epoch_seconds,
                breathing_channel=cfg.breathing_channel,
                channel_augment=cfg.breathing_channel_augment,
                augment_channels=_augment_channels(dataroot),
                train=True,
                drop_short=cfg.drop_short_recordings,
                breath_cache_dir=cfg.breath_cache_dir,
                breath_patch_epochs=cfg.breath_patch_epochs,
                artifact_mask=cfg.breath_artifact_mask,
                artifact_token_threshold=cfg.artifact_token_threshold,
                artifact_drop_frac=cfg.artifact_drop_frac,
                flat_mask=cfg.breath_flat_mask,
                flat_rel_threshold=cfg.flat_rel_threshold,
                flat_abs_threshold=cfg.flat_abs_threshold,
                eeg_rail_mask=cfg.eeg_rail_mask,
                eeg_rail_frac=cfg.eeg_rail_frac,
                load_ecg=bool(cfg.ecg_channel),
                ecg_rail_mask=cfg.ecg_rail_mask,
                ecg_rail_frac=cfg.ecg_rail_frac,
                ecg_gain_norm=cfg.ecg_gain_norm,
                ecg_kind=cfg.ecg_kind,
                breath_timebase_fix=cfg.breath_timebase_fix,
                breath_timebase_tol=cfg.breath_timebase_tol,
                breath_timebase_max=cfg.breath_timebase_max,
                breath_flip_prob=cfg.breath_flip_prob,
            )
        )
    if not train_parts:
        raise RuntimeError("no training recordings found; check data_root / dataroot")

    val_recordings = []
    if test_entries:
        by_dataset: dict[str, set[str]] = {}
        for entry in sorted(test_entries):
            dataset, name = entry.split("/")
            by_dataset.setdefault(dataset_folder(dataset), set()).add(name)
        for dataroot, names in sorted(by_dataset.items()):
            try:
                val_recordings.extend(
                    list_recordings(
                        root,
                        dataroot,
                        cfg.breathing_channel,
                        cfg.eeg_channel,
                        keep=names,
                        ecg_channel=cfg.ecg_channel or None,
                        v2_root=Path(cfg.v2_data_root) if cfg.v2_data_root else None,
                    )
                )
            except FileNotFoundError:
                continue
    else:
        val_recordings = list_recordings(
            root,
            validation_dataroot(cfg),
            cfg.breathing_channel,
            cfg.eeg_channel,
            ecg_channel=cfg.ecg_channel or None,
            v2_root=Path(cfg.v2_data_root) if cfg.v2_data_root else None,
        )
    if not val_recordings:
        raise RuntimeError("no validation recordings found")
    if cfg.val_max_recordings > 0:
        val_recordings = val_recordings[: cfg.val_max_recordings]

    validation = BreathEEGSpectrogramDataset(
        val_recordings,
        crop_len=cfg.crop_len,
        freq_bins=cfg.freq_bins,
        breath_fs=cfg.breath_fs,
        epoch_seconds=cfg.epoch_seconds,
        breathing_channel=cfg.breathing_channel,
        channel_augment=False,
        train=False,
        drop_short=False,
        breath_cache_dir=cfg.breath_cache_dir,
        breath_patch_epochs=cfg.breath_patch_epochs,
        artifact_mask=cfg.breath_artifact_mask,
        artifact_token_threshold=cfg.artifact_token_threshold,
        # Never drop a validation window: the fold is scored in full, and a
        # window the model finds hard because its breathing is unusable is a
        # window it will also face at inference. Dropping here would quietly
        # make the metric easier than the task.
        artifact_drop_frac=1.0,
        flat_mask=cfg.breath_flat_mask,
        flat_rel_threshold=cfg.flat_rel_threshold,
        flat_abs_threshold=cfg.flat_abs_threshold,
        # Validation is scored on every epoch, masked or not, so its
        # metrics stay comparable to earlier runs and to b2b.
        eeg_rail_mask=False,
        load_ecg=bool(cfg.ecg_channel),
        ecg_rail_mask=cfg.ecg_rail_mask,
        ecg_rail_frac=cfg.ecg_rail_frac,
        ecg_gain_norm=cfg.ecg_gain_norm,
        ecg_kind=cfg.ecg_kind,
        breath_timebase_fix=cfg.breath_timebase_fix,
        breath_timebase_tol=cfg.breath_timebase_tol,
        breath_timebase_max=cfg.breath_timebase_max,
    )
    return ConcatDataset(train_parts), validation


def check_training_data(cfg: TrainConfig) -> None:
    """Fail early, and cheaply, when the configured data is not there."""
    root = resolve_data_root(cfg.data_root)
    if not root.is_dir():
        raise RuntimeError(f"data root does not exist: {root}")
    if cfg.v2_data_root and not Path(cfg.v2_data_root).is_dir():
        raise RuntimeError(f"v2_data_root does not exist: {cfg.v2_data_root}")
    for dataroot in training_dataroots(cfg):
        base = root / dataroot
        if not base.is_dir():
            raise RuntimeError(f"dataset directory does not exist: {base}")
        for channel in (cfg.breathing_channel, cfg.eeg_channel):
            if not (base / channel).is_dir():
                raise RuntimeError(f"missing channel directory: {base / channel}")
    if cfg.var_split:
        name, fold = cfg.var_split.split("/")
        fold_file = Path(cfg.split_root) / name / f"test.{fold}.txt"
        if not fold_file.is_file():
            raise RuntimeError(f"fold definition not found: {fold_file}")


def collate(batch: list[dict]) -> dict:
    out = {
        "eeg": torch.from_numpy(np.stack([item["eeg"] for item in batch])),
        "breath": torch.from_numpy(np.stack([item["breath"] for item in batch])),
        "breath_mask": torch.from_numpy(
            np.stack([item["breath_mask"] for item in batch])
        ),
        "eeg_mask": torch.from_numpy(
            np.stack([item["eeg_mask"] for item in batch])
        ),
        "valid_epochs": torch.tensor(
            [int(item["valid_epochs"]) for item in batch], dtype=torch.long
        ),
        "crop_start": torch.tensor(
            [int(item["crop_start"]) for item in batch], dtype=torch.long
        ),
        "dataset": [item["dataset"] for item in batch],
        "uid": [item["uid"] for item in batch],
        "channel": [item["channel"] for item in batch],
    }
    if "stage" in batch[0]:
        out["stage"] = torch.from_numpy(np.stack([item["stage"] for item in batch]))
    if "ecg" in batch[0]:
        out["ecg"] = torch.from_numpy(np.stack([item["ecg"] for item in batch]))
        out["ecg_mask"] = torch.from_numpy(
            np.stack([item["ecg_mask"] for item in batch])
        )
    return out


def valid_mask_from_epochs(
    valid_epochs: torch.Tensor, time_bins: int
) -> torch.Tensor:
    """``[B]`` epoch counts to a broadcastable ``[B, 1, 1, T]`` float mask."""
    positions = torch.arange(time_bins, device=valid_epochs.device)
    mask = positions[None, :] < valid_epochs[:, None]
    return mask.float()[:, None, None, :]


def spectrogram_target(
    batch: dict,
    device: torch.device,
    crop_len: int,
    mask_padded: bool = True,
    eeg_rail_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The generation target and its loss mask, EEG alone or ``[EEG, ECG]``.

    Returns ``(spec [B, C, F, T], mask [B, C, 1, T] or None)``. The epoch mask
    (padding, dropped windows) covers every channel; the EEG rail mask only
    channel 0; ``ecg_mask`` (missing file, uncovered epochs, flat lead) only
    channel 1. ``mask`` is None only when nothing is masked at all.
    """
    eeg = batch["eeg"].to(device, non_blocking=True)
    epoch_mask = (
        valid_mask_from_epochs(batch["valid_epochs"].to(device, non_blocking=True), crop_len)
        if mask_padded
        else None
    )
    eeg_mask = epoch_mask
    if eeg_rail_mask:
        # Saturated EEG columns are still generated at inference; we just stop
        # supervising the model against values that were clipped, not measured.
        rail = batch["eeg_mask"].to(device, non_blocking=True)[:, None, None, :].float()
        eeg_mask = rail if eeg_mask is None else eeg_mask * rail
    if "ecg" not in batch:
        return eeg, eeg_mask
    ecg = batch["ecg"].to(device, non_blocking=True)
    ecg_mask = batch["ecg_mask"].to(device, non_blocking=True)[:, None, None, :].float()
    if epoch_mask is not None:
        ecg_mask = ecg_mask * epoch_mask
    if eeg_mask is None:
        eeg_mask = torch.ones_like(ecg_mask)
    return torch.cat([eeg, ecg], dim=1), torch.cat([eeg_mask, ecg_mask], dim=1)


class DistributedWeightedSampler(Sampler):
    """Weighted draw with replacement, split disjointly across DDP ranks.

    Every rank draws the same multinomial sample for the epoch (seeded by
    ``seed + epoch``) and takes every ``num_replicas``-th index from it, so the
    ranks see disjoint slices of one reweighted stream -- what
    b2b-pretrain-charlie gets from WeightedRandomSampler + its
    DistributedSamplerWrapper. ``set_epoch`` redraws, as DistributedSampler does.
    """

    def __init__(self, weights, num_replicas: int = 1, rank: int = 0, seed: int = 0):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples = len(self.weights) // num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        drawn = torch.multinomial(
            self.weights, self.num_samples * self.num_replicas,
            replacement=True, generator=generator,
        )
        return iter(drawn[self.rank :: self.num_replicas].tolist())

    def __len__(self) -> int:
        return self.num_samples


def training_recordings(dataset) -> list:
    """The flat Recording list of a (Concat)Dataset, in index order."""
    parts = getattr(dataset, "datasets", None) or [dataset]
    return [recording for part in parts for recording in part.recordings]


def make_loader(
    cfg: TrainConfig, dataset, train: bool, batch_size: int | None = None
) -> DataLoader:
    sampler = None
    if train and cfg.resample_by_label_weight:
        from .resample import build_sample_weights

        weights, _ = build_sample_weights(
            training_recordings(dataset),
            nsrr_csv=cfg.resample_nsrr_csv,
            hsp_csv=cfg.resample_hsp_csv,
            t=cfg.resample_ref_t,
            cap=cfg.resample_cap,
            smooth_f0=cfg.resample_smooth_f0,
            verbose=rank() == 0,
        )
        sampler = DistributedWeightedSampler(
            weights, num_replicas=world_size(), rank=rank(), seed=cfg.seed
        )
    elif is_dist():
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size(),
            rank=rank(),
            shuffle=train,
            drop_last=train,
        )
    num_workers = cfg.num_workers
    return DataLoader(
        dataset,
        batch_size=batch_size or cfg.micro_batch_size,
        sampler=sampler,
        shuffle=(sampler is None and train),
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=cfg.dataloader_prefetch if num_workers > 0 else None,
        drop_last=train,
    )


def infinite(loader: DataLoader, start_epoch: int = 0) -> Iterator[dict]:
    """Endless stream over a map-style loader, re-shuffling every pass.

    The training loop is step-based (as in FRESCO) while the dataset is
    map-style (as in b2b), so the epoch boundary lives here and the distributed
    sampler is re-seeded on every pass.
    """
    epoch = start_epoch
    while True:
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1
