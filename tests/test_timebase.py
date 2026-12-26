"""Breathing time-base fix for the HSP resampling error (breathing 25/24 long)."""

import numpy as np

from b2b_jit.datasets.aligned import BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import list_recordings
from tests.test_data import FREQ_BINS, write_recording

EPOCHS = 120
CHANGE_EPOCH = 60  # breathing doubles its rate here, in true (EEG) time


def write_stretched_breathing(root, uid, ratio):
    """A night whose breathing is labelled 10 Hz but sampled at 10 * ratio Hz."""
    write_recording(root, "shhs1_new", uid, epochs=EPOCHS)
    n = int(round(EPOCHS * 300 * ratio))
    t = np.arange(n) / (10.0 * ratio)  # true seconds
    rate = np.where(t < CHANGE_EPOCH * 30, 0.2, 0.4)  # Hz
    signal = np.sin(2 * np.pi * np.cumsum(rate) / (10.0 * ratio)).astype(np.float32)
    np.savez(
        root / "shhs1_new" / "abdominal" / f"{uid}.npz", data=signal, fs=np.int64(10)
    )


def dataset(root, **kwargs):
    recordings = list_recordings(root, "shhs1_new", "abdominal", "c4_m1_multitaper")
    return BreathEEGSpectrogramDataset(
        recordings, crop_len=EPOCHS, freq_bins=FREQ_BINS, train=False, **kwargs
    )


def change_epoch(breath):
    """First epoch whose zero-crossing count reaches the faster rate."""
    per_epoch = breath.reshape(EPOCHS, 300)
    crossings = (np.diff(np.sign(per_epoch), axis=1) != 0).sum(axis=1)
    return int(np.argmax(crossings > 18))  # 12 crossings/epoch at 0.2 Hz, 24 at 0.4


def test_stretched_breathing_is_put_back_on_the_eeg_time_base(tmp_path):
    write_stretched_breathing(tmp_path, "rec-1", 25 / 24)
    raw = dataset(tmp_path)[0]["breath"][0]
    fixed = dataset(tmp_path, breath_timebase_fix=True)[0]["breath"][0]
    # uncorrected, the change shows up 2.5 epochs late (60 * 25/24 = 62.5)
    assert change_epoch(raw) in (62, 63)
    assert change_epoch(fixed) == CHANGE_EPOCH


def test_small_rate_error_is_also_corrected(tmp_path):
    """I0002's 500 Hz sessions run ~0.8% long rather than 25/24."""
    write_stretched_breathing(tmp_path, "rec-1", 1.05)
    fixed = dataset(tmp_path, breath_timebase_fix=True)[0]["breath"][0]
    assert change_epoch(fixed) == CHANGE_EPOCH


def test_matching_lengths_are_untouched(tmp_path):
    write_stretched_breathing(tmp_path, "rec-1", 1.0)
    off = dataset(tmp_path)[0]["breath"]
    on = dataset(tmp_path, breath_timebase_fix=True)[0]["breath"]
    assert np.array_equal(off, on)


def test_mismatch_beyond_max_is_not_warped(tmp_path):
    write_stretched_breathing(tmp_path, "rec-1", 1.2)
    ds = dataset(tmp_path, breath_timebase_fix=True)
    assert ds.timebase_scale(int(EPOCHS * 300 * 1.2), 10.0, EPOCHS) is None
    assert np.array_equal(ds[0]["breath"], dataset(tmp_path)[0]["breath"])


def test_stretched_night_bypasses_the_breath_cache(tmp_path):
    write_stretched_breathing(tmp_path, "rec-1", 25 / 24)
    cache = tmp_path / "cache"
    ds = dataset(tmp_path, breath_timebase_fix=True, breath_cache_dir=str(cache))
    # a stale, uncorrected cache entry: must not be served
    target = ds.cache_path(ds.recordings[0], "abdominal")
    target.parent.mkdir(parents=True)
    np.savez(target, data=np.zeros(EPOCHS * 300, np.float32), last_sleep=np.int64(EPOCHS - 1))
    assert change_epoch(ds[0]["breath"][0]) == CHANGE_EPOCH


def _cache_entry(root, cache, uid, fix):
    import pathlib, sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from cache_breathing import build_one
    rec = dataset(root, breath_timebase_fix=fix).recordings[0]
    path = cache / "shhs1" / "abdominal" / f"{uid}.npz"
    status, _ = build_one((str(rec.breath_path("abdominal")), str(rec.stage_path), str(rec.eeg_path),
                           str(path), 10, 30, True, fix, 0.003, 0.06))
    assert status == "written", status
    return path


def test_cached_stretched_night_is_used_and_identical(tmp_path):
    write_stretched_breathing(tmp_path, "rec-1", 25 / 24)
    cache = tmp_path / "cache"
    _cache_entry(tmp_path, cache, "rec-1", fix=True)
    inline = dataset(tmp_path, breath_timebase_fix=True)[0]["breath"]
    ds = dataset(tmp_path, breath_timebase_fix=True, breath_cache_dir=str(cache))
    calls = []
    orig = ds.preprocessed_breath
    ds.preprocessed_breath = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    cached = ds[0]["breath"]
    assert not calls, "cache entry was not used"
    assert np.array_equal(inline, cached)


def test_uncorrected_entry_is_rejected_for_a_stretched_night(tmp_path):
    write_stretched_breathing(tmp_path, "rec-1", 25 / 24)
    cache = tmp_path / "cache"
    _cache_entry(tmp_path, cache, "rec-1", fix=False)  # written without the fix
    ds = dataset(tmp_path, breath_timebase_fix=True, breath_cache_dir=str(cache))
    calls = []
    orig = ds.preprocessed_breath
    ds.preprocessed_breath = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    ds[0]
    assert calls, "an uncorrected cache entry was served for a stretched night"


def test_old_format_entry_still_serves_a_normal_night(tmp_path):
    write_stretched_breathing(tmp_path, "rec-1", 1.0)
    cache = tmp_path / "cache"
    path = _cache_entry(tmp_path, cache, "rec-1", fix=True)
    old = dict(np.load(path)); old.pop("timebase_scale")  # entry from before this change
    np.savez(path, **old)
    ds = dataset(tmp_path, breath_timebase_fix=True, breath_cache_dir=str(cache))
    calls = []
    orig = ds.preprocessed_breath
    ds.preprocessed_breath = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    ds[0]
    assert not calls
