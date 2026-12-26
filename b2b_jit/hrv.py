"""R-peaks, heart-rate series and the HRV spectrogram (an alternative ECG target).

The HRV spectrogram is the power spectrum of the beat-to-beat heart-rate
series (bpm, 4 Hz) in a centred 5 min window per 30 s epoch, on 256
log-spaced rows from 0.01 to 0.5 Hz. It holds what breathing and autonomic
state drive: respiratory sinus arrhythmia (HF), apnea / arousal heart-rate
cycling (LF, VLF). See scripts/data_audit/hrv_feasibility.py for why.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.signal.windows import dpss

HR_FS = 4.0
HRV_FMIN, HRV_FMAX, HRV_ROWS = 0.01, 0.5, 256
HRV_WINDOW_S = 300
HRV_MIN_COVERAGE = 0.8
MAX_GAP_S = 2.5


def hrv_freqs(rows: int = HRV_ROWS) -> np.ndarray:
    return HRV_FMIN * (HRV_FMAX / HRV_FMIN) ** (np.arange(rows) / (rows - 1))


def r_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """R-peak times (s): 5-25 Hz band-pass, polarity from the larger tail,
    threshold 0.4x the local (15 s) mean of 3 s maxima, parabolic refinement."""
    sos = butter(3, [5.0, min(25.0, 0.45 * fs)], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, np.nan_to_num(ecg.astype(np.float64)))
    if np.percentile(-x, 99.5) > np.percentile(x, 99.5):
        x = -x
    block = int(3 * fs)
    n = len(x) // block
    if n < 10:
        return np.array([])
    maxima = x[: n * block].reshape(n, block).max(1)
    thr = np.repeat(0.4 * np.convolve(maxima, np.ones(5) / 5, mode="same"), block)
    thr = np.concatenate([thr, np.full(len(x) - len(thr), thr[-1])])
    peaks, _ = find_peaks(x, distance=int(0.33 * fs))
    peaks = peaks[x[peaks] > thr[peaks]]
    peaks = peaks[(peaks > 0) & (peaks < len(x) - 1)]
    a, b, c = x[peaks - 1], x[peaks], x[peaks + 1]
    den = a - 2 * b + c
    safe = np.where(np.abs(den) > 1e-12, den, 1.0)
    offset = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / safe, 0.0).clip(-0.5, 0.5)
    return (peaks + offset) / fs


def clean_rr(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(beat time, R-R interval) for physiological intervals within 20% of the
    local median of 11."""
    rr = np.diff(times)
    t = times[1:]
    ok = (rr > 0.33) & (rr < 2.0)
    if ok.sum() < 20:
        return t[:0], rr[:0]
    pad = np.pad(rr, 5, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 11), axis=1)
    ok &= np.abs(rr - med) < 0.2 * med
    return t[ok], rr[ok]


def hr_series(t: np.ndarray, rr: np.ndarray, duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Heart rate (bpm) on a 4 Hz grid over [0, duration) and its validity
    (inside a run of clean beats with no gap over MAX_GAP_S)."""
    grid = np.arange(0, duration_s, 1 / HR_FS)
    if len(rr) < 2:
        return np.full(len(grid), np.nan), np.zeros(len(grid), bool)
    series = interp1d(t, 60.0 / rr, bounds_error=False, fill_value=np.nan)(grid)
    gap_after = np.concatenate([np.diff(t), [np.inf]])
    k = np.searchsorted(t, grid, side="right") - 1
    inside = (k >= 0) & (k < len(t) - 1)
    valid = np.isfinite(series) & inside & (gap_after[k.clip(0, len(t) - 1)] < MAX_GAP_S)
    return series, valid


def hrv_spectrogram(series: np.ndarray, valid: np.ndarray, epochs: int, epoch_s: int = 30,
                    rows: int = HRV_ROWS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dB [rows, epochs] with NaN where unusable, mean HR per epoch (bpm),
    usable [epochs]). Multitaper (NW 2.5, 4 tapers) PSD of the linearly
    detrended HR series, bpm^2/Hz, interpolated onto hrv_freqs()."""
    per = int(epoch_s * HR_FS)
    n = int(HRV_WINDOW_S * HR_FS)
    total = epochs * per
    s = np.full(total + n, np.nan)
    v = np.zeros(total + n, bool)
    L = min(len(series), total)
    s[n // 2: n // 2 + L] = series[:L]
    v[n // 2: n // 2 + L] = valid[:L]
    starts = np.arange(epochs) * per + per // 2   # window centred on each epoch
    W = np.lib.stride_tricks.sliding_window_view(s, n)[starts]
    M = np.lib.stride_tricks.sliding_window_view(v, n)[starts]
    usable = M.mean(1) >= HRV_MIN_COVERAGE
    out = np.full((rows, epochs), np.nan, dtype=np.float32)
    hr = np.full(epochs, np.nan, dtype=np.float32)
    ep_s = series[:L]; ep_v = valid[:L]
    for e in range(epochs):
        seg = slice(e * per, min((e + 1) * per, L))
        if ep_v[seg].mean() > 0.5 if seg.stop > seg.start else False:
            hr[e] = ep_s[seg][ep_v[seg]].mean()
    idx = np.flatnonzero(usable)
    if len(idx) == 0:
        return out, hr, usable
    x = np.arange(n)
    X = np.empty((len(idx), n))
    for j, e in enumerate(idx):
        w, m = W[e], M[e]
        w = np.where(m, w, np.interp(x, x[m], w[m]))
        X[j] = w - np.polyval(np.polyfit(x, w, 1), x)
    tapers = dpss(n, 2.5, 4)
    psd = (np.abs(np.fft.rfft(X[:, None, :] * tapers[None], axis=-1)) ** 2).mean(1) / HR_FS
    f = np.fft.rfftfreq(n, 1 / HR_FS)
    q = hrv_freqs(rows)
    db = 10 * np.log10(np.stack([np.interp(q, f, p) for p in psd], 1) + 1e-6)
    out[:, idx] = db
    return out, hr, usable


def hrv_from_ecg(ecg: np.ndarray, fs: float, epochs: int, epoch_s: int = 30) -> dict:
    t, rr = clean_rr(r_peaks(ecg, fs))
    series, valid = hr_series(t, rr, epochs * epoch_s)
    data, hr, usable = hrv_spectrogram(series, valid, epochs, epoch_s)
    return dict(data=data, hr_bpm=hr, usable=usable, rr_coverage=float(valid.mean()) if len(valid) else 0.0)
