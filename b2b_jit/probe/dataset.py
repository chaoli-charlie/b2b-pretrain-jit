"""Breathing-only dataset with per-subject disease labels.

Ported from ``data_p2p/br_disease_dataset.py`` in b2b-pretrain-charlie.  The
preprocessing chain is b2b-jit's own ``preprocess_breathing``, which is
bit-for-bit equivalent to the b2b chain (``detect_motion_iterative`` ->
``signal_normalize`` -> clip at +/-6), so representations are extracted from the
same numbers the pretraining saw.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import zoom
from torch.utils.data import Dataset

from ..config import dataset_folder
from ..datasets.signal import (
    flat_token_mask,
    normalize_eeg_spectrogram,
    motion_to_token_mask,
    preprocess_breathing_with_motion,
)

BR_FS = 10
EPOCH_SEC = 30


def load_label_map(csv_path: str | Path, disease: str) -> dict[str, int]:
    """Return ``{filename_stem: 0|1}`` for rows with a non-empty label."""
    label_map: dict[str, int] = {}
    with open(csv_path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or disease not in reader.fieldnames:
            available = ", ".join(reader.fieldnames or [])
            raise ValueError(f"column {disease!r} not in {csv_path}. available: {available}")
        for row in reader:
            value = row[disease].strip()
            if value == "":
                continue
            # disease_labels_expanded.csv stores "0.0"/"1.0", which int() rejects.
            try:
                label_map[row["filename"]] = int(float(value))
            except ValueError:
                continue
    return label_map


def label_counts(label_map: dict[str, int]) -> tuple[int, int]:
    positives = sum(1 for v in label_map.values() if v == 1)
    return positives, len(label_map) - positives


def _read_fold_file(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            dataset, filename = line.split()[0].split("/")
            if not filename.endswith(".npz"):
                filename = f"{filename}.npz"
            entries.append((dataset, filename))
    return entries


def load_split_entries(
    split_root: str | Path, var_split: str
) -> tuple[list[tuple[str, str]], set[tuple[str, str]]]:
    """Return ``(all_entries, test_entries)`` for ``<name>/<fold>``.

    Matches ``load_var_all`` + ``load_split_fold``: the probe's train set is the
    fold's train file and its validation set is the fold's test file, so the
    probe's held-out subjects are exactly the pretraining run's held-out
    subjects.
    """
    name, fold = var_split.split("/")
    root = Path(split_root) / name
    train_entries = _read_fold_file(root / f"train.{fold}.txt")
    test_entries = _read_fold_file(root / f"test.{fold}.txt")
    return train_entries + test_entries, set(test_entries)


def _breath_path(
    dataset: str, filename: str, data_root: Path, bwh_root: Path | None, channel: str
) -> Path:
    root = bwh_root if (dataset == "bwh" and bwh_root is not None) else data_root
    return root / dataset_folder(dataset) / channel / filename


def build_probe_samples(
    label_map: dict[str, int],
    split_root: str | Path,
    var_split: str,
    data_root: str | Path,
    channel: str = "abdominal",
    bwh_root: str | Path | None = None,
    fallback_channels: tuple[str, ...] = ("thorax",),
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], dict[str, int]]:
    """Split labelled recordings into probe-train and probe-val sample lists."""
    data_root = Path(data_root)
    bwh_root = Path(bwh_root) if bwh_root else None
    all_entries, test_entries = load_split_entries(split_root, var_split)

    train: list[tuple[Path, int]] = []
    val: list[tuple[Path, int]] = []
    stats = {"no_label": 0, "no_file": 0, "train": 0, "val": 0}

    for dataset, filename in all_entries:
        uid = Path(filename).stem
        if uid not in label_map:
            stats["no_label"] += 1
            continue
        path = None
        for candidate in (channel, *fallback_channels):
            option = _breath_path(dataset, filename, data_root, bwh_root, candidate)
            if option.is_file():
                path = option
                break
        if path is None:
            stats["no_file"] += 1
            continue
        sample = (path, label_map[uid])
        if (dataset, filename) in test_entries:
            val.append(sample)
        else:
            train.append(sample)

    stats["train"] = len(train)
    stats["val"] = len(val)
    return train, val, stats


def _last_sleep_epoch(breath_path: Path) -> int | None:
    """Index of the last scored sleep epoch, or None when no stage file exists."""
    stage_path = breath_path.parents[1] / "stage" / f"{breath_path.stem}.npz"
    try:
        with np.load(stage_path) as handle:
            stage_fs = handle["fs"]
            stage = handle["data"][::30] if stage_fs == 1 else handle["data"]
    except Exception:
        return None
    valid = np.where((stage > 0) & (stage <= 5))[0]
    if len(valid) == 0:
        return None
    return int(valid[-1])


def load_full_breath(breath_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one recording, trim to the sleep period, preprocess, keep the mask.

    Returns ``(signal, motion)``. The probe must condition on exactly the mask
    training used, or it reads a representation the model was never trained to
    produce.
    """
    with np.load(breath_path) as handle:
        br_1d, fs = handle["data"], float(handle["fs"])
    if fs != BR_FS:
        br_1d = zoom(br_1d, BR_FS / fs)
    last_sleep = _last_sleep_epoch(breath_path)
    if last_sleep is not None:
        br_1d = br_1d[: (last_sleep + 1) * EPOCH_SEC * BR_FS]
    return preprocess_breathing_with_motion(br_1d, BR_FS)


class BreathBagDataset(Dataset):
    """One night per item, cut into non-overlapping ``crop_len``-epoch crops.

    Returns ``(bag, label)`` with ``bag`` of shape ``(N_crops, 1, crop_samples)``.
    A night shorter than one crop is zero-padded to exactly one crop, matching
    the b2b loader.
    """

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        crop_len: int = 512,
        train: bool = True,
        max_crops: int = 0,
        vflip_prob: float = 0.0,
        breath_patch_epochs: int = 2,
        artifact_mask: bool = False,
        artifact_token_threshold: float = 0.5,
        flat_mask: bool = False,
        flat_rel_threshold: float = 0.1,
        flat_abs_threshold: float = 0.02,
    ) -> None:
        self.samples = samples
        self.crop_len = crop_len
        self.train = train
        self.max_crops = max_crops
        self.vflip_prob = vflip_prob
        self.crop_samples = crop_len * EPOCH_SEC * BR_FS
        self.artifact_mask = artifact_mask
        self.artifact_token_threshold = artifact_token_threshold
        self.flat_mask = flat_mask
        self.flat_rel_threshold = flat_rel_threshold
        self.flat_abs_threshold = flat_abs_threshold
        self.samples_per_token = breath_patch_epochs * EPOCH_SEC * BR_FS
        self.breath_tokens = crop_len // breath_patch_epochs

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        breath_path, label = self.samples[index]
        br_1d, motion = load_full_breath(breath_path)
        span = self.crop_samples

        if len(br_1d) < span:
            padded = np.zeros(span, dtype=np.float32)
            padded[: len(br_1d)] = br_1d
            padded_motion = np.ones(span, dtype=bool)
            padded_motion[: len(motion)] = motion
            br_1d, motion = padded, padded_motion

        remainder = len(br_1d) % span
        if self.train and remainder > 0:
            offset = random.randint(0, remainder)
            br_1d, motion = br_1d[offset:], motion[offset:]

        n_crops = max(1, len(br_1d) // span)
        if self.max_crops > 0 and n_crops > self.max_crops:
            # Keep the middle of the night; the edges are the noisiest part.
            offset = ((n_crops - self.max_crops) // 2) * span
            br_1d, motion = br_1d[offset:], motion[offset:]
            n_crops = self.max_crops
        crops = np.stack([br_1d[i * span : (i + 1) * span] for i in range(n_crops)])

        bag = torch.from_numpy(np.ascontiguousarray(crops[:, None, :], dtype=np.float32))
        if self.train and self.vflip_prob > 0.0 and random.random() < self.vflip_prob:
            bag = -bag

        masks = np.ones((n_crops, self.breath_tokens), dtype=bool)
        for i in range(n_crops):
            window = slice(i * span, (i + 1) * span)
            if self.artifact_mask:
                masks[i] &= motion_to_token_mask(
                    motion[window],
                    self.samples_per_token,
                    self.breath_tokens,
                    self.artifact_token_threshold,
                )
            if self.flat_mask:
                masks[i] &= flat_token_mask(
                    br_1d[window],
                    self.samples_per_token,
                    self.breath_tokens,
                    self.flat_rel_threshold,
                    self.flat_abs_threshold,
                )
        return bag, torch.from_numpy(np.ascontiguousarray(masks)), label

    def __repr__(self) -> str:
        positives = sum(1 for _, label in self.samples if label == 1)
        return (
            f"BreathBagDataset(n={len(self.samples)}, pos={positives}, "
            f"neg={len(self.samples) - positives}, crop_len={self.crop_len}, "
            f"train={self.train})"
        )


def bag_collate(batch):
    """Collate variable-length bags into ``(bags, masks, labels)``."""
    bags = [item[0] for item in batch]
    masks = [item[1] for item in batch]
    labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
    return bags, masks, labels


def label_universe(csv_path: str | Path) -> set[str]:
    """Every ``filename`` in the label CSV, regardless of which columns are set.

    The representation cache is built over this set so that one extraction pass
    serves every disease column.
    """
    with open(csv_path, newline="") as handle:
        return {row["filename"] for row in csv.DictReader(handle)}


def build_probe_entries(
    uids: set[str],
    split_root: str | Path,
    var_split: str,
    data_root: str | Path,
    channel: str = "abdominal",
    bwh_root: str | Path | None = None,
    fallback_channels: tuple[str, ...] = ("thorax",),
) -> tuple[list[tuple[Path, str, str, bool]], dict[str, int]]:
    """Resolve breathing files for ``uids`` inside a fold, label-independently.

    Returns ``[(breath_path, dataset, uid, is_val)]`` and a stats dict.
    """
    data_root = Path(data_root)
    bwh_root = Path(bwh_root) if bwh_root else None
    all_entries, test_entries = load_split_entries(split_root, var_split)

    resolved: list[tuple[Path, str, str, bool]] = []
    stats = {"not_in_csv": 0, "no_file": 0, "train": 0, "val": 0}
    seen: set[str] = set()

    for dataset, filename in all_entries:
        uid = Path(filename).stem
        if uid not in uids:
            stats["not_in_csv"] += 1
            continue
        if uid in seen:
            continue
        path = None
        for candidate in (channel, *fallback_channels):
            option = _breath_path(dataset, filename, data_root, bwh_root, candidate)
            if option.is_file():
                path = option
                break
        if path is None:
            stats["no_file"] += 1
            continue
        seen.add(uid)
        is_val = (dataset, filename) in test_entries
        resolved.append((path, dataset, uid, is_val))
        stats["val" if is_val else "train"] += 1

    return resolved, stats


def eeg_path_for(
    dataset: str, uid: str, data_root: str | Path, eeg_channel: str = "c4_m1_multitaper"
) -> Path:
    """Spectrogram path for a resolved entry, mirroring the training loader."""
    return Path(data_root) / dataset_folder(dataset) / eeg_channel / f"{uid}.npz"


class EEGBagDataset(Dataset):
    """Ground-truth EEG spectrogram features, as the ceiling for the probe.

    The breathing probe asks how much clinical signal a breathing-derived
    representation carries. That is only interpretable against how much the
    REAL EEG carries for the same subjects, same fold, same classifier. This
    dataset provides that reference, and touches no model at all.

    Each crop's spectrogram is summarised into ``token_groups`` consecutive
    time segments, each the per-frequency mean and standard deviation over its
    span -- so the head sees the same temporal granularity as the model taps,
    at 2 * freq_bins dimensions instead of hidden_size.
    """

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        eeg_paths: list[Path],
        datasets: list[str],
        crop_len: int = 512,
        token_groups: int = 16,
        freq_bins: int = 256,
        max_crops: int = 0,
    ) -> None:
        if not (len(samples) == len(eeg_paths) == len(datasets)):
            raise ValueError("samples, eeg_paths and datasets must be parallel")
        self.samples = samples
        self.eeg_paths = eeg_paths
        self.datasets = datasets
        self.crop_len = crop_len
        self.token_groups = token_groups
        self.freq_bins = freq_bins
        self.max_crops = max_crops

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        _, label = self.samples[index]
        eeg_path = self.eeg_paths[index]
        with np.load(eeg_path) as handle:
            spec = np.asarray(handle["data"], dtype=np.float32)

        # Same sleep-period trim the training loader applies.
        last_sleep = _last_sleep_epoch(eeg_path)
        if last_sleep is not None:
            spec = spec[:, : last_sleep + 1]
        spec = normalize_eeg_spectrogram(spec, self.datasets[index])

        epochs = spec.shape[1]
        if epochs < self.crop_len:
            padded = np.zeros((self.freq_bins, self.crop_len), dtype=np.float32)
            padded[:, :epochs] = spec[:, :epochs]
            spec = padded
            epochs = self.crop_len

        n_crops = max(1, epochs // self.crop_len)
        if self.max_crops > 0 and n_crops > self.max_crops:
            offset = ((n_crops - self.max_crops) // 2) * self.crop_len
            spec = spec[:, offset:]
            n_crops = self.max_crops

        per_group = self.crop_len // self.token_groups
        features = np.empty(
            (n_crops, self.token_groups, 2 * self.freq_bins), dtype=np.float16
        )
        for crop in range(n_crops):
            window = spec[:, crop * self.crop_len : (crop + 1) * self.crop_len]
            grouped = window.reshape(self.freq_bins, self.token_groups, per_group)
            features[crop, :, : self.freq_bins] = grouped.mean(axis=2).T
            features[crop, :, self.freq_bins :] = grouped.std(axis=2).T

        flat = features.reshape(-1, 2 * self.freq_bins)
        return torch.from_numpy(flat), label
