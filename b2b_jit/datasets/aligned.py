"""Paired breathing / EEG-spectrogram windows.

A map-style dataset: one item is a ``crop_len``-epoch window holding the raw
breathing trace (10 Hz) and the aligned EEG multitaper spectrogram normalised to
[-1, 1].  This is the same window the MAGE model consumed, except the EEG side
stays continuous instead of being replaced by cached VQGAN token indices.
"""

from __future__ import annotations

import random
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom
from torch.utils.data import Dataset

from .paths import Recording
from .signal import (
    ecg_gain_offset,
    ecg_quality_mask,
    eeg_quality_mask,
    flat_token_mask,
    motion_to_token_mask,
    normalize_ecg_scalogram,
    normalize_hrv_spectrogram,
    hrv_artifact_mask,
    normalize_eeg_spectrogram,
    preprocess_breathing_with_motion,
)

# The value a zero-padded epoch takes after normalisation (-20 dB).
PAD_VALUE = -1.0


def timebase_scale(
    breath_len: int,
    fs: float,
    eeg_epochs: int,
    epoch_seconds: int,
    fix: bool,
    tol: float,
    max_mismatch: float,
) -> float | None:
    """Factor mapping a breathing trace onto the EEG's time base, or None.

    None: the fix is off, the lengths agree to within ``tol`` (every NSRR
    cohort, I0003, I0004), or they differ by more than ``max_mismatch``, which
    is not a rate error this fix understands.
    """
    if not fix or eeg_epochs <= 0:
        return None
    ratio = breath_len / float(fs) / epoch_seconds / eeg_epochs
    if abs(ratio - 1.0) <= tol or abs(ratio - 1.0) > max_mismatch:
        return None
    return 1.0 / ratio


def load_preprocessed_breath(
    breath_path,
    last_sleep: int,
    eeg_epochs: int,
    breath_fs: int,
    epoch_seconds: int,
    timebase_fix: bool,
    timebase_tol: float,
    timebase_max: float,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Sleep-trimmed, motion-normalised breathing, its motion mask, and the
    time-base scale applied (None if none).

    The ONE implementation used by both the dataset and
    scripts/cache_breathing.py, so a cached trace is exactly what the loader
    would compute.
    """
    samples_per_epoch = breath_fs * epoch_seconds
    with np.load(breath_path) as handle:
        br_1d, fs = handle["data"], handle["fs"]
    scale = timebase_scale(
        len(br_1d), float(fs), eeg_epochs, epoch_seconds,
        timebase_fix, timebase_tol, timebase_max,
    )
    if fs != breath_fs:
        br_1d = zoom(br_1d, breath_fs / float(fs))
    if scale is not None:
        br_1d = zoom(br_1d, eeg_epochs * samples_per_epoch / len(br_1d))
    br_1d = br_1d[: (last_sleep + 1) * samples_per_epoch]
    data, motion = preprocess_breathing_with_motion(br_1d, breath_fs)
    return data, motion, scale


class BreathEEGSpectrogramDataset(Dataset):
    def __init__(
        self,
        recordings: list[Recording],
        crop_len: int = 512,
        freq_bins: int = 256,
        breath_fs: int = 10,
        epoch_seconds: int = 30,
        breathing_channel: str = "abdominal",
        channel_augment: bool = False,
        augment_channels: tuple[str, ...] = ("abdominal", "thorax", "airflow", "rf"),
        train: bool = True,
        drop_short: bool = False,
        breath_cache_dir: str | None = None,
        breath_patch_epochs: int = 2,
        artifact_mask: bool = False,
        artifact_token_threshold: float = 0.5,
        artifact_drop_frac: float = 0.5,
        flat_mask: bool = False,
        flat_rel_threshold: float = 0.1,
        flat_abs_threshold: float = 0.02,
        eeg_rail_mask: bool = False,
        eeg_rail_frac: float = 0.5,
        load_ecg: bool = False,
        ecg_rail_mask: bool = False,
        ecg_rail_frac: float = 0.5,
        ecg_gain_norm: bool = False,
        ecg_kind: str = "scalogram",
        breath_timebase_fix: bool = False,
        breath_timebase_tol: float = 0.003,
        breath_timebase_max: float = 0.06,
        breath_flip_prob: float = 0.0,
    ):
        if not recordings:
            raise ValueError("BreathEEGSpectrogramDataset received no recordings")
        self.recordings = recordings
        self.crop_len = crop_len
        self.freq_bins = freq_bins
        self.breath_fs = breath_fs
        self.epoch_seconds = epoch_seconds
        self.samples_per_epoch = breath_fs * epoch_seconds
        self.breathing_channel = breathing_channel
        self.channel_augment = channel_augment
        self.augment_channels = augment_channels
        self.train = train
        self.drop_short = drop_short
        self.breath_cache_dir = Path(breath_cache_dir) if breath_cache_dir else None
        self._cache_miss_warned = False
        # Breathing-artefact masking. `artifact_token_threshold` is the fraction
        # of a token's span that must be flagged before the token is dropped;
        # `artifact_drop_frac` is the fraction of a window's tokens that may be
        # dropped before the whole window is discarded (via valid_epochs=0)
        # rather than trained on as near-unconditional.
        self.breath_patch_epochs = breath_patch_epochs
        self.artifact_mask = artifact_mask
        self.artifact_token_threshold = artifact_token_threshold
        self.artifact_drop_frac = artifact_drop_frac
        self.flat_mask = flat_mask
        self.flat_rel_threshold = flat_rel_threshold
        self.flat_abs_threshold = flat_abs_threshold
        self.eeg_rail_mask = eeg_rail_mask
        self.eeg_rail_frac = eeg_rail_frac
        # ECG is an optional second target on the same epoch grid. A recording
        # without it still trains EEG: its ECG is all padding with ecg_mask 0.
        self.load_ecg = load_ecg
        self.ecg_rail_mask = ecg_rail_mask
        self.ecg_rail_frac = ecg_rail_frac
        # Remove each night's ECG gain (one scalar, see signal.ecg_gain_offset).
        self.ecg_gain_norm = ecg_gain_norm
        # "scalogram" (ECG waveform CWT) or "hrv" (heart-rate-series
        # spectrogram, scripts/extract_hrv_spectrograms.py): same grid,
        # different normalisation and quality mask.
        if ecg_kind not in ("scalogram", "hrv"):
            raise ValueError(f"unknown ecg_kind {ecg_kind!r}")
        self.ecg_kind = ecg_kind
        # HSP breathing (I0002/I0006/S0001) was resampled with the wrong source
        # rate: the 10 Hz channels run 25/24 (or ~1.008) longer than the EEG,
        # ECG and stages of the same night, so breathing drifts up to ~20 min
        # late by morning. With the fix on, a breathing trace whose length is
        # off from the EEG's by more than `tol` (and at most `max`) is
        # resampled onto the EEG's time base before preprocessing.
        self.breath_timebase_fix = breath_timebase_fix
        self.breath_timebase_tol = breath_timebase_tol
        self.breath_timebase_max = breath_timebase_max
        # Breathing polarity augmentation, as b2b-pretrain-charlie's
        # --br_flip_prob: RIP belt polarity is wiring, not physiology, and the
        # cohorts share no convention. Training windows only.
        self.breath_flip_prob = breath_flip_prob
        self.samples_per_token = breath_patch_epochs * self.samples_per_epoch
        self.breath_tokens = crop_len // breath_patch_epochs

    def __len__(self) -> int:
        return len(self.recordings)

    # ------------------------------------------------------------------ io
    def _load_stage(self, recording: Recording, num_epochs: int) -> np.ndarray:
        try:
            with np.load(recording.stage_path) as handle:
                fs = handle["fs"]
                data = handle["data"]
            data = data[::30] if fs == 1 else data
        except Exception:
            data = np.zeros(0, dtype=np.float32)
        if data.size == 0:
            # Missing or EMPTY (388 I0006 files hold 0 epochs): no hypnogram,
            # so nothing to trim by. An empty array used to give last_sleep=-1,
            # trim the night to 0 epochs and crash the loader.
            return np.ones(num_epochs, dtype=np.float32) * 9
        return data

    def _select_breath_path(self, recording: Recording) -> Path:
        if self.channel_augment and self.train:
            available = [
                channel
                for channel in self.augment_channels
                if recording.breath_path(channel).is_file()
            ]
            if available:
                return recording.breath_path(random.choice(available))
        return recording.breath_path(self.breathing_channel)

    # --------------------------------------------------------- breath cache
    def cache_path(self, recording: Recording, channel: str) -> Path:
        assert self.breath_cache_dir is not None
        return (
            self.breath_cache_dir
            / recording.dataset
            / channel
            / f"{recording.uid}.npz"
        )

    def _load_cached_breath(
        self, recording: Recording, channel: str, last_sleep: int,
        expected_scale: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the cached preprocessed trace, or None to fall back.

        ``last_sleep`` is stored with the cache because the preprocessing runs on
        the sleep-trimmed signal and ``detect_motion_iterative`` is global over
        it -- a different trim would give a different result, so a mismatch must
        force recomputation rather than silently use stale values.
        """
        if self.breath_cache_dir is None:
            return None
        path = self.cache_path(recording, channel)
        try:
            with np.load(path) as handle:
                if int(handle["last_sleep"]) != int(last_sleep):
                    return None
                # The time-base correction baked into the entry must be the one
                # this night needs now. Entries written before the fix carry no
                # record and are uncorrected: valid only where none is needed.
                cached_scale = (
                    float(handle["timebase_scale"]) if "timebase_scale" in handle else None
                )
                if cached_scale is not None and cached_scale == 0.0:
                    cached_scale = None  # written as 0.0 meaning "no correction"
                if (cached_scale is None) != (expected_scale is None) or (
                    expected_scale is not None and abs(cached_scale - expected_scale) > 1e-9
                ):
                    return None
                if self.artifact_mask and "motion" not in handle:
                    # A cache written before artefact masking has no mask to
                    # give. Recomputing is correct; silently treating the
                    # recording as artefact-free would not be.
                    return None
                data = handle["data"]
                if "motion" in handle:
                    # Stored bit-packed; motion_bits gives the true length.
                    bits = int(handle["motion_bits"]) if "motion_bits" in handle else len(data)
                    motion = np.unpackbits(
                        np.asarray(handle["motion"], dtype=np.uint8)
                    )[:bits].astype(bool)
                else:
                    motion = np.zeros(len(data), dtype=bool)
                return data, motion
        except (FileNotFoundError, OSError, KeyError, ValueError):
            if not self._cache_miss_warned:
                print(
                    f"[breath-cache] miss for {recording.dataset}/{recording.uid}"
                    f" ({path}); computing on the fly",
                    flush=True,
                )
                self._cache_miss_warned = True
            return None

    def timebase_scale(self, breath_len: int, fs: float, eeg_epochs: int) -> float | None:
        """Factor mapping the breathing trace onto the EEG's time base, or None.

        None means the lengths agree to within ``breath_timebase_tol`` (every
        NSRR cohort, I0003, I0004) or the fix is off. A mismatch beyond
        ``breath_timebase_max`` is not a rate error this fix understands, so
        it is left alone rather than warped.
        """
        return timebase_scale(
            breath_len, fs, eeg_epochs, self.epoch_seconds,
            self.breath_timebase_fix, self.breath_timebase_tol, self.breath_timebase_max,
        )

    def _raw_breath_scale(self, breath_path: Path, eeg_epochs: int) -> float | None:
        """:meth:`timebase_scale` from the file header alone (no signal read)."""
        if not self.breath_timebase_fix:
            return None
        with zipfile.ZipFile(breath_path) as archive, archive.open("data.npy") as f:
            version = np.lib.format.read_magic(f)
            read = (
                np.lib.format.read_array_header_1_0
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            length = read(f)[0][0]
        with np.load(breath_path) as handle:
            fs = float(handle["fs"])
        return self.timebase_scale(length, fs, eeg_epochs)

    def preprocessed_breath(
        self,
        recording: Recording,
        breath_path: Path,
        last_sleep: int,
        eeg_epochs: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sleep-trimmed, motion-normalised breathing and its motion mask.

        ``eeg_epochs`` is the untrimmed EEG length, used by the time-base fix.
        """
        data, motion, _ = load_preprocessed_breath(
            breath_path, last_sleep, eeg_epochs, self.breath_fs, self.epoch_seconds,
            self.breath_timebase_fix, self.breath_timebase_tol, self.breath_timebase_max,
        )
        return data, motion

    def _load_ecg(self, recording: Recording, epochs: int) -> tuple[np.ndarray, np.ndarray]:
        """The normalised ECG scalogram on the recording's first ``epochs`` epochs.

        Returns ``(ecg [F, epochs], usable [epochs])``. The cache may hold only
        a crop of the night (mros2 caps at 1920 epochs from
        ``cached_start_epoch``), and may run an epoch past the EEG (wsc), so
        columns are placed by absolute epoch and anything uncovered is padding
        with ``usable`` False.
        """
        ecg = np.full((self.freq_bins, epochs), PAD_VALUE, dtype=np.float32)
        usable = np.zeros(epochs, dtype=bool)
        if recording.ecg_path is None:
            return ecg, usable
        with np.load(recording.ecg_path) as handle:
            data = handle["data"]
            start = int(handle["cached_start_epoch"]) if "cached_start_epoch" in handle else 0
            hrv_usable = handle["usable"] if self.ecg_kind == "hrv" else None
        if data.shape[0] != self.freq_bins:
            raise ValueError(
                f"{recording.ecg_path}: expected {self.freq_bins} frequency bins, "
                f"got {data.shape[0]}"
            )
        lo, hi = max(start, 0), min(start + data.shape[1], epochs)
        if hi <= lo:
            return ecg, usable
        if self.ecg_kind == "hrv":
            # night median over the whole file, not just this window
            night = normalize_hrv_spectrogram(data, hrv_usable.astype(bool))
            ecg[:, lo:hi] = night[:, lo - start : hi - start]
            ok = hrv_usable.astype(bool) & np.isfinite(data.astype(np.float32)).all(axis=0)
            if self.ecg_rail_mask:   # the HRV counterpart of the flat-lead mask
                ok &= ~hrv_artifact_mask(data, ok)
            usable[lo:hi] = ok[lo - start : hi - start]
            return ecg, usable
        raw = data[:, lo - start : hi - start]
        # Flat-lead detection below still uses the raw dB rails.
        scaled = raw
        if self.ecg_gain_norm:
            # measured over the whole cached night, not just this window
            scaled = raw.astype(np.float32) - ecg_gain_offset(data, self.ecg_rail_frac)
        ecg[:, lo:hi] = normalize_ecg_scalogram(scaled)
        usable[lo:hi] = (
            ecg_quality_mask(raw, self.ecg_rail_frac) if self.ecg_rail_mask else True
        )
        return ecg, usable

    # -------------------------------------------------------------- window
    def __getitem__(self, index: int, crop_start: int | None = None) -> dict:
        recording = self.recordings[index]
        with np.load(recording.eeg_path) as handle:
            spec = handle["data"]
        if spec.shape[0] != self.freq_bins:
            raise ValueError(
                f"{recording.eeg_path}: expected {self.freq_bins} frequency bins, "
                f"got {spec.shape[0]}"
            )

        stage = self._load_stage(recording, spec.shape[1])
        try:
            last_sleep = int(np.where((stage > 0) & (stage <= 5))[0][-1])
        except IndexError:
            last_sleep = len(stage) - 1

        breath_path = self._select_breath_path(recording)

        # Trim both modalities to the same epoch window, then to a common length.
        eeg_epochs = spec.shape[1]
        spec = spec[:, : last_sleep + 1]
        # v2 traces get their own cache key: the channel folder name alone
        # would collide with the original. The entry must also carry the same
        # time-base correction this night needs (see _load_cached_breath).
        cache_channel = breath_path.parent.name + ("_v2" if recording.is_v2(breath_path) else "")
        cached = self._load_cached_breath(
            recording, cache_channel, last_sleep,
            expected_scale=self._raw_breath_scale(breath_path, eeg_epochs),
        )
        if cached is None:
            br_1d, motion = self.preprocessed_breath(
                recording, breath_path, last_sleep, eeg_epochs
            )
        else:
            br_1d, motion = cached
        epochs = min(spec.shape[1], br_1d.shape[0] // self.samples_per_epoch)
        if epochs <= 0:
            raise ValueError(f"{recording.uid}: no overlapping breathing / EEG epochs")
        if self.drop_short and epochs < self.crop_len:
            raise ValueError(
                f"{recording.uid}: only {epochs} epochs, need {self.crop_len}"
            )
        spec = spec[:, :epochs]
        br_1d = br_1d[: epochs * self.samples_per_epoch]
        motion = motion[: epochs * self.samples_per_epoch]

        eeg_usable = (
            eeg_quality_mask(spec, recording.dataset, self.eeg_rail_frac)
            if self.eeg_rail_mask
            else np.ones(spec.shape[1], dtype=bool)
        )
        spec = normalize_eeg_spectrogram(spec, recording.dataset)
        if self.load_ecg:
            ecg, ecg_usable = self._load_ecg(recording, epochs)
        # Sleep stage per epoch on the same grid (-1 = unknown or padding); used
        # by validation's night-level SWA metrics, never by the loss.
        stage_epochs = np.full(epochs, -1, dtype=np.int8)
        known = min(len(stage), epochs)
        stage_epochs[:known] = np.nan_to_num(np.asarray(stage[:known], dtype=np.float32), nan=-1)

        # Pad short recordings up to one full window; padding is excluded from
        # the loss through valid_epochs.
        valid_epochs = min(epochs, self.crop_len)
        if epochs < self.crop_len:
            padded_spec = np.full(
                (self.freq_bins, self.crop_len), PAD_VALUE, dtype=np.float32
            )
            padded_spec[:, :epochs] = spec
            spec = padded_spec
            padded_usable = np.zeros(self.crop_len, dtype=bool)
            padded_usable[:epochs] = eeg_usable[:epochs]
            eeg_usable = padded_usable
            if self.load_ecg:
                padded_ecg = np.full_like(padded_spec, PAD_VALUE)
                padded_ecg[:, :epochs] = ecg
                ecg = padded_ecg
                padded_ecg_usable = np.zeros(self.crop_len, dtype=bool)
                padded_ecg_usable[:epochs] = ecg_usable
                ecg_usable = padded_ecg_usable
            padded_breath = np.zeros(
                self.crop_len * self.samples_per_epoch, dtype=np.float32
            )
            padded_breath[: br_1d.shape[0]] = br_1d
            # Padding carries no breathing, so it is unusable by definition.
            padded_motion = np.ones(
                self.crop_len * self.samples_per_epoch, dtype=bool
            )
            padded_motion[: motion.shape[0]] = motion
            padded_stage = np.full(self.crop_len, -1, dtype=np.int8)
            padded_stage[:epochs] = stage_epochs
            stage_epochs = padded_stage
            br_1d = padded_breath
            motion = padded_motion
            start = 0
        else:
            if crop_start is None:
                start = (
                    random.randint(0, epochs - self.crop_len)
                    if self.train and epochs > self.crop_len
                    else 0
                )
            else:
                start = int(crop_start)
            start = max(0, min(start, epochs - self.crop_len))
            spec = spec[:, start : start + self.crop_len]
            eeg_usable = eeg_usable[start : start + self.crop_len]
            stage_epochs = stage_epochs[start : start + self.crop_len]
            if self.load_ecg:
                ecg = ecg[:, start : start + self.crop_len]
                ecg_usable = ecg_usable[start : start + self.crop_len]
            window = slice(
                start * self.samples_per_epoch,
                (start + self.crop_len) * self.samples_per_epoch,
            )
            br_1d = br_1d[window]
            motion = motion[window]
            valid_epochs = self.crop_len

        if self.artifact_mask or self.flat_mask:
            breath_mask = np.ones(self.breath_tokens, dtype=bool)
            if self.artifact_mask:
                breath_mask &= motion_to_token_mask(
                    motion,
                    self.samples_per_token,
                    self.breath_tokens,
                    self.artifact_token_threshold,
                )
            if self.flat_mask:
                breath_mask &= flat_token_mask(
                    br_1d,
                    self.samples_per_token,
                    self.breath_tokens,
                    self.flat_rel_threshold,
                    self.flat_abs_threshold,
                )
            # A window whose breathing is mostly unusable would train the model
            # to generate EEG from almost nothing. valid_epochs=0 removes it
            # from the loss without changing the batch shape, which keeps DDP
            # happy where dropping the row would not.
            if float((~breath_mask).mean()) > self.artifact_drop_frac:
                valid_epochs = 0
        else:
            breath_mask = np.ones(self.breath_tokens, dtype=bool)

        # Applied last: after detect_motion_iterative (whose thresholds are not
        # sign-symmetric) and after the masks, which are all sign-invariant.
        # Equivalent to flipping the raw trace, as charlie notes: the mean
        # subtraction is odd-symmetric, the trimmed std and the clip symmetric.
        if self.train and self.breath_flip_prob > 0 and random.random() < self.breath_flip_prob:
            br_1d = -br_1d

        item = {
            "eeg": np.ascontiguousarray(spec[None], dtype=np.float32),
            "eeg_mask": np.ascontiguousarray(eeg_usable, dtype=bool),
            "breath": np.ascontiguousarray(br_1d[None], dtype=np.float32),
            "breath_mask": np.ascontiguousarray(breath_mask, dtype=bool),
            "valid_epochs": np.int64(valid_epochs),
            "crop_start": np.int64(start),
            "stage": np.ascontiguousarray(stage_epochs, dtype=np.int8),
            "dataset": recording.dataset,
            "uid": recording.uid,
            "channel": breath_path.parent.name,
        }
        if self.load_ecg:
            item["ecg"] = np.ascontiguousarray(ecg[None], dtype=np.float32)
            item["ecg_mask"] = np.ascontiguousarray(ecg_usable, dtype=bool)
        return item
