"""R-peak detection and the HRV spectrogram on synthetic ECG."""

import numpy as np

from b2b_jit.hrv import HR_FS, clean_rr, hr_series, hrv_freqs, hrv_from_ecg, r_peaks


def synthetic_ecg(fs=64, minutes=20, hr=60.0, rsa_hz=0.25, rsa_bpm=6.0, invert=False, seed=0):
    """Gaussian R-waves at an RSA-modulated rate, plus noise and baseline wander."""
    rng = np.random.default_rng(seed)
    dur = minutes * 60
    beats, t = [], 0.5
    while t < dur - 1:
        beats.append(t)
        t += 60.0 / (hr + rsa_bpm * np.sin(2 * np.pi * rsa_hz * t))
    beats = np.array(beats)
    x = np.arange(int(dur * fs)) / fs
    ecg = np.zeros_like(x)
    for b in beats:
        i = int(b * fs)
        sl = slice(max(i - 5, 0), i + 6)
        ecg[sl] += np.exp(-0.5 * ((x[sl] - b) / 0.012) ** 2)
    ecg += 0.05 * rng.standard_normal(len(x)) + 0.3 * np.sin(2 * np.pi * 0.2 * x)
    return (-ecg if invert else ecg), beats


def test_r_peaks_find_every_beat_either_polarity():
    for invert in (False, True):
        ecg, beats = synthetic_ecg(invert=invert)
        found = r_peaks(ecg, 64)
        assert abs(len(found) - len(beats)) <= 2
        nearest = np.abs(found[:, None] - beats[None]).min(1)
        assert np.median(nearest) < 0.01


def test_clean_rr_drops_missed_beat():
    times = np.arange(0, 100, 1.0)
    times = np.delete(times, 50)          # one missed beat -> a 2 s interval
    t, rr = clean_rr(times)
    assert len(rr) == len(times) - 2 and np.allclose(rr, 1.0)


def test_hr_series_invalid_across_gap():
    times = np.concatenate([np.arange(0, 60, 1.0), np.arange(70, 120, 1.0)])
    t, rr = clean_rr(times)
    s, v = hr_series(t, rr, 120)
    grid = np.arange(0, 120, 1 / HR_FS)
    assert not v[(grid > 61) & (grid < 69)].any()
    assert np.allclose(s[v], 60.0)


def test_hrv_spectrogram_peaks_at_rsa_frequency():
    ecg, _ = synthetic_ecg(minutes=20, rsa_hz=0.25)
    epochs = 40
    out = hrv_from_ecg(ecg, 64, epochs)
    assert out["data"].shape == (256, epochs)
    assert out["usable"][10:30].all() and not out["usable"][:2].any()  # 5 min window at the edges
    f = hrv_freqs()
    col = out["data"][:, 20]
    assert abs(f[np.argmax(col)] - 0.25) < 0.02
    assert abs(np.nanmean(out["hr_bpm"]) - 60) < 1.5
    assert np.isnan(out["data"][:, 0]).all()


def test_flat_segment_marks_epochs_unusable():
    ecg, _ = synthetic_ecg(minutes=20)
    ecg[int(8 * 60 * 64): int(10 * 60 * 64)] = 0.0   # 2 min lead-off
    out = hrv_from_ecg(ecg, 64, 40)
    assert not out["usable"][16:20].any()
    assert out["usable"][30:34].all()


# ------------------------------------------------------------ dataset / losses
import torch

from b2b_jit.datasets.aligned import BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import list_recordings
from b2b_jit.datasets.signal import HRV_DB_HALF_RANGE, normalize_hrv_spectrogram
from b2b_jit.perceptual import HRV_BANDS, ecg_band_correlation_loss, ecg_band_rows
from tests.test_data import FREQ_BINS, write_recording


def test_normalize_hrv_removes_night_median_and_masks_nan():
    spec = np.random.default_rng(0).normal(12.0, 6.0, size=(256, 30)).astype(np.float32)
    usable = np.ones(30, bool)
    spec[:, :3] = np.nan; usable[:3] = False
    out = normalize_hrv_spectrogram(spec, usable)
    assert np.isclose(np.median(out[:, 3:]), 0.0, atol=1e-3)
    assert (out[:, :3] == -1).all() and out.min() >= -1 and out.max() <= 1
    shifted = normalize_hrv_spectrogram(spec + 9.0, usable)   # a night 9 dB louder
    assert np.allclose(out, shifted, atol=1e-5)


def test_dataset_loads_hrv_with_its_usable_mask(tmp_path):
    write_recording(tmp_path, "shhs1_new", "a", epochs=20)
    d = tmp_path / "shhs1_new" / "hrv_spectrograms"; d.mkdir(parents=True)
    data = np.random.default_rng(1).normal(10, 5, size=(FREQ_BINS, 20)).astype(np.float16)
    usable = np.ones(20, bool); usable[:3] = False; data[:, :3] = np.nan
    np.savez(d / "a.npz", data=data, usable=usable, cached_start_epoch=np.int32(0))
    recs = list_recordings(tmp_path, "shhs1_new", "abdominal", "c4_m1_multitaper", ecg_channel="hrv_spectrograms")
    ds = BreathEEGSpectrogramDataset(recs, crop_len=16, freq_bins=FREQ_BINS, train=False,
                                     load_ecg=True, ecg_rail_mask=True, ecg_kind="hrv")
    item = ds[0]
    m = item["ecg_mask"]
    assert np.isfinite(item["ecg"]).all() and np.abs(item["ecg"]).max() <= 1
    assert m.dtype == bool and (m.sum() >= 1)


def test_hrv_band_rows_cover_their_frequencies():
    f = 0.01 * 50 ** (np.arange(256) / 255)
    rows = ecg_band_rows(HRV_BANDS["hf"], 256, kind="hrv")
    assert f[rows.start] >= 0.15 - 1e-9 and f[rows.stop - 1] <= 0.5 + 1e-9


def test_hrv_band_corr_loss_uses_hrv_bands():
    g = torch.Generator().manual_seed(0)
    target = torch.randn(3, 1, 256, 64, generator=g)
    value, per = ecg_band_correlation_loss(target + 0.3, target, torch.ones(3, 1, 1, 64), torch.ones(3), kind="hrv")
    assert set(per) == set(HRV_BANDS) and float(value) < 1e-5


def test_hrv_artifact_mask_flags_sustained_hot_runs_only():
    from b2b_jit.datasets.signal import hrv_artifact_mask
    spec = np.random.default_rng(2).normal(10, 2, size=(256, 200)).astype(np.float32)
    spec[:, 50:58] += 20      # 8-epoch arousal burst: kept
    spec[:, 120:160] += 20    # 40-epoch noisy-ECG block: masked
    m = hrv_artifact_mask(spec, np.ones(200, bool))
    assert m[120:160].all() and not m[50:58].any() and m.sum() == 40
