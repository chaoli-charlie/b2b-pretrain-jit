"""Extract and cache frozen representations for the downstream probe.

Extraction is the expensive half of probing and it does not depend on the
label, so it runs once per (checkpoint, tap) and is reused by every disease.
Each subject's night becomes a ``(N_crops * token_groups, D)`` matrix: the
crop's tokens are mean-pooled into ``token_groups`` consecutive groups, which
keeps the within-night temporal structure the MIL attention pools over while
making the cache small enough to hold in memory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import BreathBagDataset, EEGBagDataset, bag_collate
from .encoder import ProbeEncoder


def group_tokens(rep: torch.Tensor, groups: int) -> torch.Tensor:
    """``(N, tokens, D) -> (N, groups, D)`` by mean-pooling consecutive tokens."""
    n, tokens, dim = rep.shape
    if groups <= 0 or groups >= tokens:
        return rep
    if tokens % groups:
        raise ValueError(f"tokens={tokens} is not divisible by token_groups={groups}")
    return rep.reshape(n, groups, tokens // groups, dim).mean(dim=2)


def cache_key(
    checkpoint: str, weights: str, tap: str, tap_t: float, token_groups: int, extras: dict
) -> str:
    payload = json.dumps(
        {
            "checkpoint": str(Path(checkpoint).resolve()),
            "weights": weights,
            "tap": tap,
            "tap_t": tap_t,
            "token_groups": token_groups,
            **extras,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


@torch.no_grad()
def extract_representations(
    encoder: ProbeEncoder,
    samples: list[tuple[Path, int]],
    crop_len: int,
    device: torch.device,
    token_groups: int = 16,
    batch_subjects: int = 8,
    max_crops: int = 0,
    num_workers: int = 8,
    breath_patch_epochs: int = 2,
    artifact_mask: bool = False,
    artifact_token_threshold: float = 0.5,
    flat_mask: bool = False,
    flat_rel_threshold: float = 0.1,
    flat_abs_threshold: float = 0.02,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
    log_every: int = 50,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return one ``(tokens, D)`` float16 array per subject, plus the labels."""
    dataset = BreathBagDataset(
        samples,
        crop_len=crop_len,
        train=False,
        max_crops=max_crops,
        breath_patch_epochs=breath_patch_epochs,
        artifact_mask=artifact_mask,
        artifact_token_threshold=artifact_token_threshold,
        flat_mask=flat_mask,
        flat_rel_threshold=flat_rel_threshold,
        flat_abs_threshold=flat_abs_threshold,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_subjects,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=bag_collate,
        pin_memory=True,
    )
    reps: list[np.ndarray] = []
    labels: list[int] = []
    use_autocast = autocast_dtype is not None and device.type == "cuda"

    for index, (bags, masks, batch_labels) in enumerate(loader):
        sizes = [bag.shape[0] for bag in bags]
        crops = torch.cat(bags, dim=0).to(device, non_blocking=True)
        breath_mask = torch.cat(masks, dim=0).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=use_autocast):
            out = encoder(crops, breath_mask)
        out = group_tokens(out.float(), token_groups)
        start = 0
        for size in sizes:
            block = out[start : start + size]
            reps.append(block.reshape(-1, block.shape[-1]).half().cpu().numpy())
            start += size
        labels.extend(batch_labels.tolist())
        if log_every and index % log_every == 0:
            done = min((index + 1) * batch_subjects, len(dataset))
            print(f"  [extract] {done}/{len(dataset)} subjects", flush=True)

    return reps, np.asarray(labels, dtype=np.int64)


def save_cache(path: Path, reps: list[np.ndarray], labels: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray([rep.shape[0] for rep in reps], dtype=np.int64)
    stacked = np.concatenate(reps, axis=0) if reps else np.zeros((0, 0), dtype=np.float16)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, features=stacked, lengths=lengths, labels=labels, meta=json.dumps(meta))
    tmp.replace(path)


def load_cache(path: Path) -> tuple[list[np.ndarray], np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as handle:
        stacked = handle["features"]
        lengths = handle["lengths"]
        labels = handle["labels"]
        meta = json.loads(str(handle["meta"]))
    reps: list[np.ndarray] = []
    offset = 0
    for length in lengths:
        reps.append(stacked[offset : offset + int(length)])
        offset += int(length)
    return reps, labels, meta


def _eeg_collate(batch):
    return [item[0] for item in batch], [item[1] for item in batch]


@torch.no_grad()
def extract_eeg_features(
    samples: list[tuple[Path, int]],
    eeg_paths: list[Path],
    datasets: list[str],
    crop_len: int,
    token_groups: int = 16,
    freq_bins: int = 256,
    max_crops: int = 0,
    batch_subjects: int = 32,
    num_workers: int = 8,
    log_every: int = 100,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Ground-truth EEG features, in the same cache format as a model tap.

    No model is involved: this is the reference the breathing representation is
    measured against, so it must share everything except the features.
    """
    dataset = EEGBagDataset(
        samples, eeg_paths, datasets,
        crop_len=crop_len, token_groups=token_groups,
        freq_bins=freq_bins, max_crops=max_crops,
    )
    loader = DataLoader(
        dataset, batch_size=batch_subjects, shuffle=False,
        num_workers=num_workers, collate_fn=_eeg_collate, pin_memory=False,
    )
    reps: list[np.ndarray] = []
    labels: list[int] = []
    for index, (features, batch_labels) in enumerate(loader):
        for tensor in features:
            reps.append(tensor.numpy())
        labels.extend(batch_labels)
        if log_every and index % log_every == 0:
            done = min((index + 1) * batch_subjects, len(dataset))
            print(f"  [extract-eeg] {done}/{len(dataset)} subjects", flush=True)
    return reps, np.asarray(labels, dtype=np.int64)
