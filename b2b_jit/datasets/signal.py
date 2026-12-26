"""Breathing and EEG preprocessing.

Ported verbatim in behaviour from ``data_p2p/aligned_dataset.py`` in
b2b-pretrain-charlie so that a JiT model trains on exactly the same signals the
MAGE model saw: motion-normalised breathing clipped to +-6, and a per-dataset
aligned multitaper spectrogram mapped to [-1, 1].
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import minimum_filter1d

# Per-dataset mean/std of the multitaper spectrogram in dB, used to align
# datasets before the shared [-1, 1] mapping.
ALIGNED_STATS: dict[str, dict[str, float]] = {
    "ccshs": {"mean": 0.4213640074271885, "std": 7.395859733929116},
    "cfs": {"mean": 1.3612672235005336, "std": 7.575428862315675},
    "chat1": {"mean": 1.3546649038219283, "std": 7.636493651472888},
    "chat2": {"mean": 2.4929910971924363, "std": 7.9745212457360335},
    "chat3": {"mean": 0.9429685936671752, "std": 7.707307127997005},
    "mesa": {"mean": 1.466195731979208, "std": 7.712298470228064},
    "mgh": {"mean": 0.24429507138800224, "std": 7.904617755001884},
    "mros1": {"mean": 0.941889231341317, "std": 7.30831191494888},
    "mros2": {"mean": 1.603525356720479, "std": 7.918002397315058},
    "nchsdb": {"mean": 2.561886382150586, "std": 7.251682066490709},
    "p18c": {"mean": -3.0697254073179012, "std": 7.8435600355050195},
    "shhs1": {"mean": 1.0549906171573409, "std": 7.755320380727721},
    "shhs2": {"mean": 1.1439162216833065, "std": 7.660754221187555},
    "sof": {"mean": 2.1395514508444347, "std": 7.917152202640998},
    "stages": {"mean": -0.865584007335107, "std": 7.245959905383303},
    "wsc": {"mean": -1.3445393796967249, "std": 9.067851423937215},
    "bwh": {"mean": 0.36843229186221144, "std": 8.877110018603302},
}

# HSP subject sites + sleepfm, ported from b2b-pretrain/data_p2p/aligned_dataset.py.
# Age-anchored at the 60-70y band like the cohorts above; I0003 is pediatric and
# was aligned at the 10-20y band instead. Computed on the exactly-paired set.
ALIGNED_STATS.update(
    {
        "I0002": {"mean": -0.13588877053042156, "std": 8.717364510680207},
        "I0003": {"mean": 2.197750457733294, "std": 8.348743018773396},
        "I0004": {"mean": 1.64966739521012, "std": 8.720549575381282},
        "I0006": {"mean": -1.0052744631172295, "std": 8.634566752872244},
        "S0001": {"mean": 0.5147122371282455, "std": 8.402195219648071},
        "sleepfm": {"mean": 1.4521119188692349, "std": 1.5343027755655674},
    }
)

TARGET_MEAN = 0.0
TARGET_STD = 7.0
# The dB window that maps onto [0, 1] before the final [-1, 1] rescale.
EEG_DB_MIN = -20.0
EEG_DB_MAX = 30.0


def label_to_interval(label: np.ndarray, val: int = 0) -> np.ndarray:
    hit = (label == val).astype(int)
    a = np.concatenate([np.zeros((1,)), hit.flatten(), np.zeros((1,))], axis=0)
    a = np.diff(a, axis=0)
    left = np.where(a == 1)[0]
    right = np.where(a == -1)[0]
    return np.array([*zip(left, right)], dtype=np.int32)


def signal_std(signal: np.ndarray) -> float:
    if len(signal) < 10:
        return 1
    cut = int(len(signal) * 0.1)
    std = np.std(np.sort(signal)[cut:-cut])
    return 1 if std == 0 else std


def signal_normalize(signal: np.ndarray) -> np.ndarray:
    """Mean-subtract (IN PLACE) and divide by the trimmed std.

    The in-place ``-=`` is deliberate: b2b-pretrain-charlie relies on it. When
    ``signal_crop_motion`` calls this, the caller's working buffer inside
    ``detect_motion_iterative`` is left mean-subtracted, and the rest of the
    recursion sees the shifted signal.  Copying instead changes the training
    data (differences of O(1) in clipped units), so keep the mutation.
    """
    signal -= np.mean(signal)
    return signal / signal_std(signal)


def signal_crop_motion(signal, window: int = 10, fs: int = 10, threshold: float = 5):
    signal_norm = signal_normalize(signal)
    threshold = max(np.max(np.abs(signal_norm)) * 0.5, threshold)
    normal_part = np.abs(signal_norm) < threshold
    normal_part = minimum_filter1d(normal_part, int(window * fs))
    indices = np.where(normal_part == 1)[0]
    return signal_norm[indices], indices


def signal_clip(signal: np.ndarray, clip_limit: float = 6) -> np.ndarray:
    return np.clip(signal, -clip_limit, clip_limit)


def detect_motion_iterative(signal: np.ndarray, fs: int = 10, level: int = 3):
    """Recursively renormalise breathing amplitude around motion artefacts.

    One deliberate difference from b2b-pretrain-charlie: the recursive call
    forwards ``fs``, where the original omits it and so falls back to fs=10 at
    every level below the first.  This is inert in practice -- the loader
    resamples breathing to 10 Hz before calling this -- and the two are
    bitwise identical at fs=10 (see tests/test_preprocessing_parity.py).
    """
    signal = signal.copy()
    motion = np.ones(len(signal), dtype=int)
    right_most_ratio = 1
    if level == 0 or len(signal) < 30 * fs:
        std = signal_std(signal)
        signal = signal / std
        right_most_ratio = 1 / std
        motion *= 0
    else:
        cropped, indices = signal_crop_motion(signal, window=10, threshold=10, fs=fs)
        if level == 3 and len(cropped) == len(signal):
            cropped, indices = signal_crop_motion(
                signal, window=10, threshold=6, fs=fs
            )
        motion[indices] = 0
        stable_periods = label_to_interval(motion, 0)
        for i, (p0, p1) in enumerate(stable_periods):
            signal_norm, right_r, motion_seg = detect_motion_iterative(
                signal[p0:p1], fs=fs, level=level - 1
            )
            signal[p0:p1] = signal_norm
            motion[p0:p1] = motion_seg
            if i != len(stable_periods) - 1:
                signal[p1 : stable_periods[i + 1][0]] *= right_r
            else:
                right_most_ratio = right_r
    signal = np.clip(signal, -8, 8)
    return signal, right_most_ratio, motion


def preprocess_breathing_with_motion(
    br_1d: np.ndarray, fs: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess a breathing trace and keep the motion mask.

    ``detect_motion_iterative`` already computes a per-sample motion flag on the
    way to renormalising amplitude around artefacts; the plain
    ``preprocess_breathing`` throws it away. It is an amplitude-excursion
    detector with 10 s granularity (see ``signal_crop_motion``): it catches
    movement bursts and gain steps, not a flat belt or a slow baseline drift.

    Returns ``(signal, motion)`` where ``motion`` is 1 on artefact samples.
    """
    signal, _, motion = detect_motion_iterative(np.asarray(br_1d), fs)
    signal = signal_normalize(signal)
    return signal_clip(signal).astype(np.float32), np.asarray(motion, dtype=bool)


def preprocess_breathing(br_1d: np.ndarray, fs: int = 10) -> np.ndarray:
    """Motion-normalise, standardise and clip a raw breathing trace.

    Bit-for-bit equivalent to the sequence in ``data_p2p/aligned_dataset.py``.
    The input dtype is preserved through the arithmetic (breathing arrives as
    float32 on disk) and only the result is cast, because the in-place
    mean subtraction makes the working precision observable.
    """
    signal, _ = preprocess_breathing_with_motion(br_1d, fs)
    return signal


def flat_token_mask(
    signal: np.ndarray,
    samples_per_token: int,
    tokens: int,
    rel_threshold: float = 0.1,
    abs_threshold: float = 0.02,
) -> np.ndarray:
    """Flag breathing tokens whose signal is flat (a dead or detached sensor).

    ``detect_motion_iterative`` cannot see this: it flags LARGE amplitude
    excursions, so a belt that comes loose -- low amplitude, not high -- reads
    as perfectly clean. Measured overlap between the two masks is under 0.6%,
    i.e. they catch disjoint failures.

    Two thresholds, OR'd, because either alone has a blind spot:

    * ``rel_threshold`` compares a token's std to the MEDIAN OVER THE TOKENS
      PASSED IN -- the 512-epoch window, not the whole night. Robust to gain,
      but blind when the window itself is mostly flat, since the median is then
      flat too.
    * ``abs_threshold`` is on the preprocessed scale, where ``signal_normalize``
      has divided by the trimmed std so a healthy trace sits near 1. This
      catches the all-flat recording the relative test misses.

    Returns a bool array of length ``tokens``: True means usable breathing.
    """
    span = samples_per_token * tokens
    if len(signal) < span:
        # Padding is not breathing. Flag it explicitly rather than relying on
        # zeros falling under abs_threshold, which fails if that is set to 0.
        padded = np.zeros(span, dtype=np.float32)
        padded[: len(signal)] = signal[: len(signal)]
        pad_from = len(signal)
        signal = padded
    else:
        signal = signal[:span]
        pad_from = span
    per_token = signal.reshape(tokens, samples_per_token).std(axis=1)
    scale = float(np.median(per_token))
    flat = per_token < abs_threshold
    if scale > 0:
        flat |= per_token < rel_threshold * scale
    flat |= np.arange(tokens) * samples_per_token >= pad_from
    return ~flat


def motion_to_token_mask(
    motion: np.ndarray, samples_per_token: int, tokens: int, threshold: float = 0.5
) -> np.ndarray:
    """Aggregate a per-sample motion flag to a per-token usable mask.

    Returns a bool array of length ``tokens``: True means the token carries
    usable breathing. A token spans ``breath_patch_epochs`` epochs (60 s at the
    default), so a rule is needed for partial corruption; ``threshold`` is the
    fraction of the span that must be artefact before the token is dropped.
    Short input is padded as unusable, matching the zero padding the signal
    itself gets.
    """
    span = samples_per_token * tokens
    if len(motion) < span:
        padded = np.ones(span, dtype=bool)
        padded[: len(motion)] = motion[: len(motion)]
        motion = padded
    else:
        motion = motion[:span]
    per_token = motion.reshape(tokens, samples_per_token).mean(axis=1)
    return per_token <= threshold


def normalize_eeg_spectrogram(spec: np.ndarray, dataset: str) -> np.ndarray:
    """Map a dB multitaper spectrogram to [-1, 1].

    Datasets present in :data:`ALIGNED_STATS` are first standardised to the
    shared (mean, std); unknown datasets are used as-is, which is what the MAGE
    loader does after printing a warning.
    """
    spec = spec.astype(np.float32)
    stats = ALIGNED_STATS.get(dataset)
    if stats is not None:
        spec = (spec - stats["mean"]) / stats["std"] * TARGET_STD + TARGET_MEAN
    spec = np.clip(spec, EEG_DB_MIN, EEG_DB_MAX)
    spec = (spec - EEG_DB_MIN) / (EEG_DB_MAX - EEG_DB_MIN)
    return ((spec - 0.5) / 0.5).astype(np.float32)


def eeg_rail_fraction(spec: np.ndarray, dataset: str) -> np.ndarray:
    """Per-epoch fraction of frequency bins pinned at the dB clip bounds.

    Must be computed on the aligned-but-UNCLIPPED spectrogram: after
    ``normalize_eeg_spectrogram`` has clipped, a saturated epoch and a merely
    loud one are indistinguishable. This repeats the alignment rather than
    changing that function, whose output is pinned by the b2b parity tests.
    """
    spec = spec.astype(np.float32)
    stats = ALIGNED_STATS.get(dataset)
    if stats is not None:
        spec = (spec - stats["mean"]) / stats["std"] * TARGET_STD + TARGET_MEAN
    return ((spec <= EEG_DB_MIN) | (spec >= EEG_DB_MAX)).mean(axis=0)


def eeg_quality_mask(
    spec: np.ndarray, dataset: str, rail_frac: float = 0.5
) -> np.ndarray:
    """Per-epoch usable mask for an EEG spectrogram. True means usable.

    Flags only saturation: an epoch where more than ``rail_frac`` of the
    spectrum sits on the clip bounds. Measured on real data, 98% of what this
    flags was already marked unscorable by a human scorer, while N2, N3 and REM
    are hit at 0-1% -- so it does not mistake stable deep sleep for damage.

    Deliberately narrow. Level and spectral-tilt outlier tests were tried and
    rejected: they flagged 6-17% of epochs and were measuring sleep stage
    rather than damage. Scoring those features within stage removed the bias
    but still found no clean boundary, and in mros1 caught only 19% of the
    epochs known to be saturated. This rule catches roughly a fifth of the
    genuinely unusable epochs, and very little else.
    """
    return eeg_rail_fraction(spec, dataset) <= rail_frac


def denormalize_eeg_spectrogram(spec: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_eeg_spectrogram` (up to dataset alignment)."""
    spec = (np.asarray(spec, dtype=np.float32) + 1.0) / 2.0
    return spec * (EEG_DB_MAX - EEG_DB_MIN) + EEG_DB_MIN


# ECG scalograms (``ecg_scalograms/``): 256 log-spaced bins over 0.5-40 Hz, one
# column per 30 s epoch, in dB. Measured per-file p1/p50/p99 medians across the
# cohorts sit around -30 / -5 / +6 dB; chat1/chat3 floor at -60 dB on flat or
# absent ECG, which the lower bound clips onto the rail. No per-dataset
# alignment: the cohort medians spread only -3.7 to -7.9 dB.
ECG_DB_MIN = -40.0
ECG_DB_MAX = 20.0


# Population median of ECG scalogram dB (per-file medians across cohorts sit
# around -4 to -8 dB); the reference level for per-recording gain removal.
ECG_GAIN_TARGET_DB = -5.0


def ecg_gain_offset(spec: np.ndarray, rail_frac: float = 0.5,
                    target_db: float = ECG_GAIN_TARGET_DB) -> float:
    """dB to SUBTRACT from a recording's ECG scalogram to remove its gain.

    One scalar per night: the median dB over all bins of the non-flat epochs,
    minus ``target_db``. It removes the per-recording level (electrode contact,
    amplifier gain; ~15% of ECG variance) and keeps the heart-rate band
    position, the spectral envelope's shape and every within-night change.
    """
    spec = spec.astype(np.float32)
    usable = ecg_quality_mask(spec, rail_frac)
    if not usable.any():
        return 0.0
    return float(np.median(spec[:, usable]) - target_db)


def normalize_ecg_scalogram(spec: np.ndarray) -> np.ndarray:
    """Clip a dB ECG scalogram to ``[ECG_DB_MIN, ECG_DB_MAX]`` and map to [-1, 1]."""
    spec = np.clip(spec.astype(np.float32), ECG_DB_MIN, ECG_DB_MAX)
    spec = (spec - ECG_DB_MIN) / (ECG_DB_MAX - ECG_DB_MIN)
    return ((spec - 0.5) / 0.5).astype(np.float32)


def denormalize_ecg_scalogram(spec: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_ecg_scalogram`."""
    spec = (np.asarray(spec, dtype=np.float32) + 1.0) / 2.0
    return spec * (ECG_DB_MAX - ECG_DB_MIN) + ECG_DB_MIN


# HRV spectrograms (b2b_jit/hrv.py): dB of the heart-rate series PSD. Each
# night's median over its usable epochs is removed (the level is not
# predictable from breathing), then +-HRV_DB_HALF_RANGE maps to [-1, 1].
# Per-night 1st / 99th percentiles sit at -23 / +19 dB from the median in
# every NSRR cohort.
HRV_DB_HALF_RANGE = 25.0


def normalize_hrv_spectrogram(spec: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """dB HRV spectrogram [F, T] (NaN where unusable) -> [-1, 1] around the
    night median; unusable columns become -1 (they are masked anyway)."""
    spec = spec.astype(np.float32)
    usable = usable & np.isfinite(spec).all(axis=0)
    out = np.full(spec.shape, -1.0, dtype=np.float32)
    if usable.any():
        median = float(np.median(spec[:, usable]))
        out[:, usable] = np.clip((spec[:, usable] - median) / HRV_DB_HALF_RANGE, -1.0, 1.0)
    return out


HRV_ARTIFACT_DB = 10.0
HRV_ARTIFACT_RUN = 20


def hrv_artifact_mask(spec: np.ndarray, usable: np.ndarray, hot_db: float = HRV_ARTIFACT_DB,
                      min_run: int = HRV_ARTIFACT_RUN) -> np.ndarray:
    """True for epochs in a sustained broadband-hot run: >= ``min_run``
    consecutive epochs whose median over rows is > ``hot_db`` above the night
    median. That is noisy ECG giving false beats that pass the R-R filter
    (typically lights-on wake); an arousal burst is at most ~10 epochs wide
    at the 5 min window. scripts/data_audit/hrv_artifact_check.py: 0.1-1.4%
    of in-sleep epochs per cohort, 4.6% in I0004."""
    spec = spec.astype(np.float32)
    usable = usable & np.isfinite(spec).all(axis=0)
    out = np.zeros(spec.shape[1], dtype=bool)
    if not usable.any():
        return out
    level = np.full(spec.shape[1], -np.inf, dtype=np.float32)
    level[usable] = np.median(spec[:, usable] - np.median(spec[:, usable]), axis=0)
    hot = np.concatenate([[False], level > hot_db, [False]])
    edges = np.flatnonzero(np.diff(hot.astype(np.int8)))
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start >= min_run:
            out[start:stop] = True
    return out


def denormalize_hrv_spectrogram(spec: np.ndarray) -> np.ndarray:
    """[-1, 1] -> dB relative to the night median."""
    return np.asarray(spec, dtype=np.float32) * HRV_DB_HALF_RANGE


def ecg_quality_mask(spec: np.ndarray, rail_frac: float = 0.5) -> np.ndarray:
    """Per-epoch usable mask for a dB ECG scalogram. True means usable.

    The ECG analogue of :func:`eeg_quality_mask`: an epoch with more than
    ``rail_frac`` of its bins on the clip bounds is a flat or missing lead (the
    -60 dB floor in chat1/chat3), not a heartbeat, so it is not supervised.
    """
    spec = spec.astype(np.float32)
    rail = ((spec <= ECG_DB_MIN) | (spec >= ECG_DB_MAX)).mean(axis=0)
    return rail <= rail_frac
