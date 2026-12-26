import pathlib

import numpy as np
import pytest
import torch

from b2b_jit.data import collate, valid_mask_from_epochs
from b2b_jit.datasets.aligned import PAD_VALUE, BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import list_recordings, load_fold
from b2b_jit.datasets.signal import (
    ALIGNED_STATS,
    denormalize_eeg_spectrogram,
    normalize_eeg_spectrogram,
    preprocess_breathing,
)

FREQ_BINS = 8
SAMPLES_PER_EPOCH = 300


def write_recording(root, dataroot, uid, epochs, breath_fs=10, stage_all_sleep=True):
    base = root / dataroot
    rng = np.random.default_rng(abs(hash(uid)) % 2**32)
    for channel in ("abdominal", "thorax"):
        (base / channel).mkdir(parents=True, exist_ok=True)
        np.savez(
            base / channel / f"{uid}.npz",
            data=rng.normal(size=epochs * 30 * breath_fs).astype(np.float32),
            fs=np.int64(breath_fs),
        )
    (base / "c4_m1_multitaper").mkdir(parents=True, exist_ok=True)
    np.savez(
        base / "c4_m1_multitaper" / f"{uid}.npz",
        data=rng.normal(loc=2.0, scale=6.0, size=(FREQ_BINS, epochs)).astype(
            np.float32
        ),
    )
    (base / "stage").mkdir(parents=True, exist_ok=True)
    stage = np.full(epochs, 2 if stage_all_sleep else 0, dtype=np.float32)
    np.savez(base / "stage" / f"{uid}.npz", data=stage, fs=np.int64(30))


def make_dataset(root, epochs, crop_len, train=True):
    write_recording(root, "shhs1_new", "rec-1", epochs)
    recordings = list_recordings(
        root, "shhs1_new", "abdominal", "c4_m1_multitaper"
    )
    assert [r.uid for r in recordings] == ["rec-1"]
    return BreathEEGSpectrogramDataset(
        recordings,
        crop_len=crop_len,
        freq_bins=FREQ_BINS,
        train=train,
    )


def test_window_shapes_and_range(tmp_path):
    dataset = make_dataset(tmp_path, epochs=24, crop_len=16)
    item = dataset[0]
    assert item["eeg"].shape == (1, FREQ_BINS, 16)
    assert item["breath"].shape == (1, 16 * SAMPLES_PER_EPOCH)
    assert int(item["valid_epochs"]) == 16
    assert item["dataset"] == "shhs1"
    assert item["channel"] == "abdominal"
    assert item["eeg"].min() >= -1.0 and item["eeg"].max() <= 1.0
    assert abs(item["breath"]).max() <= 6.0


def test_short_recording_is_padded_and_marked(tmp_path):
    dataset = make_dataset(tmp_path, epochs=6, crop_len=16)
    item = dataset[0]
    assert int(item["valid_epochs"]) == 6
    assert np.allclose(item["eeg"][0, :, 6:], PAD_VALUE)
    assert not np.allclose(item["eeg"][0, :, :6], PAD_VALUE)
    assert np.allclose(item["breath"][0, 6 * SAMPLES_PER_EPOCH :], 0.0)


def test_drop_short_raises(tmp_path):
    dataset = make_dataset(tmp_path, epochs=6, crop_len=16)
    dataset.drop_short = True
    with pytest.raises(ValueError):
        dataset[0]


def test_crop_start_selects_window(tmp_path):
    dataset = make_dataset(tmp_path, epochs=32, crop_len=8, train=False)
    first = dataset.__getitem__(0, crop_start=0)
    later = dataset.__getitem__(0, crop_start=8)
    assert int(later["crop_start"]) == 8
    assert not np.allclose(first["eeg"], later["eeg"])
    # Deterministic when train=False and no crop_start is given.
    assert np.allclose(dataset[0]["eeg"], first["eeg"])


def test_tail_wake_epochs_are_trimmed(tmp_path):
    """Epochs after the last sleep epoch are dropped, as in the MAGE loader."""
    root = tmp_path
    write_recording(root, "shhs1_new", "rec-1", epochs=20)
    stage = np.full(20, 2.0, dtype=np.float32)
    stage[10:] = 0.0  # awake tail
    np.savez(root / "shhs1_new" / "stage" / "rec-1.npz", data=stage, fs=np.int64(30))
    recordings = list_recordings(root, "shhs1_new", "abdominal", "c4_m1_multitaper")
    dataset = BreathEEGSpectrogramDataset(
        recordings, crop_len=16, freq_bins=FREQ_BINS, train=True
    )
    assert int(dataset[0]["valid_epochs"]) == 10


def test_collate_and_valid_mask(tmp_path):
    dataset = make_dataset(tmp_path, epochs=24, crop_len=16)
    batch = collate([dataset[0], dataset[0]])
    assert batch["eeg"].shape == (2, 1, FREQ_BINS, 16)
    assert batch["breath"].shape == (2, 1, 16 * SAMPLES_PER_EPOCH)
    assert batch["valid_epochs"].tolist() == [16, 16]
    mask = valid_mask_from_epochs(torch.tensor([16, 4]), 16)
    assert mask.shape == (2, 1, 1, 16)
    assert mask[0].sum() == 16 and mask[1].sum() == 4


def test_breath_cache_is_bitwise_identical(tmp_path):
    """A cached window must equal the on-the-fly window exactly."""
    cache = tmp_path / "cache"
    dataset = make_dataset(tmp_path, epochs=24, crop_len=16)
    reference = dataset.__getitem__(0, crop_start=3)

    # build the cache entry the way scripts/cache_breathing.py does
    cached_dataset = BreathEEGSpectrogramDataset(
        dataset.recordings, crop_len=16, freq_bins=FREQ_BINS, train=False,
        breath_cache_dir=str(cache),
    )
    recording = dataset.recordings[0]
    with np.load(recording.stage_path) as handle:
        fs = handle["fs"]
        stage = handle["data"][::30] if fs == 1 else handle["data"]
    last_sleep = int(np.where((stage > 0) & (stage <= 5))[0][-1])
    data, motion = cached_dataset.preprocessed_breath(
        recording, recording.breath_path("abdominal"), last_sleep
    )
    path = cached_dataset.cache_path(recording, "abdominal")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        data=data.astype(np.float32),
        motion=np.packbits(motion),
        motion_bits=np.int64(len(data)),
        last_sleep=np.int64(last_sleep),
    )

    cached = cached_dataset.__getitem__(0, crop_start=3)
    assert np.array_equal(cached["breath"], reference["breath"]), "breath differs"
    assert np.array_equal(cached["eeg"], reference["eeg"]), "eeg differs"
    assert int(cached["valid_epochs"]) == int(reference["valid_epochs"])


def test_cache_builder_writes_a_loadable_entry(tmp_path):
    """scripts/cache_breathing.build_one must produce a readable .npz.

    Regression test: np.savez appends '.npz' to any path lacking that suffix, so
    an atomic-write temp name of '<uid>.npz.tmp' is written as
    '<uid>.npz.tmp.npz' and the rename fails.
    """
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from cache_breathing import build_one

    dataset = make_dataset(tmp_path, epochs=24, crop_len=16)
    recording = dataset.recordings[0]
    cache_path = tmp_path / "cache" / "shhs1" / "abdominal" / f"{recording.uid}.npz"
    status, nbytes = build_one(
        (
            str(recording.breath_path("abdominal")),
            str(recording.stage_path),
            str(recording.eeg_path),
            str(cache_path),
            10,
            30,
            False,
            False,  # timebase_fix
            0.003,
            0.06,
        )
    )
    assert status == "written", status
    assert nbytes > 0
    assert cache_path.is_file(), "cache entry missing (temp-file rename bug)"
    assert not list(cache_path.parent.glob("*.tmp*")), "temp file left behind"
    with np.load(cache_path) as handle:
        assert handle["data"].dtype == np.float32
        assert int(handle["last_sleep"]) == 23

    # and the dataset must consume it, bitwise
    cached_dataset = BreathEEGSpectrogramDataset(
        dataset.recordings, crop_len=16, freq_bins=FREQ_BINS, train=False,
        breath_cache_dir=str(tmp_path / "cache"),
    )
    assert np.array_equal(
        cached_dataset.__getitem__(0, crop_start=2)["breath"],
        dataset.__getitem__(0, crop_start=2)["breath"],
    )


def test_breath_cache_falls_back_on_stale_trim(tmp_path):
    """A cache entry built against a different sleep trim must be ignored."""
    cache = tmp_path / "cache"
    dataset = make_dataset(tmp_path, epochs=24, crop_len=16)
    cached_dataset = BreathEEGSpectrogramDataset(
        dataset.recordings, crop_len=16, freq_bins=FREQ_BINS, train=False,
        breath_cache_dir=str(cache),
    )
    recording = dataset.recordings[0]
    path = cached_dataset.cache_path(recording, "abdominal")
    path.parent.mkdir(parents=True, exist_ok=True)
    # deliberately wrong trim index and obviously wrong values
    np.savez(path, data=np.zeros(16 * SAMPLES_PER_EPOCH, dtype=np.float32),
             last_sleep=np.int64(3))
    item = cached_dataset.__getitem__(0, crop_start=0)
    assert not np.allclose(item["breath"], 0.0), "stale cache was used"
    assert np.array_equal(item["breath"], dataset.__getitem__(0, crop_start=0)["breath"])


def test_breath_cache_missing_file_falls_back(tmp_path):
    dataset = make_dataset(tmp_path, epochs=24, crop_len=16)
    cached_dataset = BreathEEGSpectrogramDataset(
        dataset.recordings, crop_len=16, freq_bins=FREQ_BINS, train=False,
        breath_cache_dir=str(tmp_path / "does-not-exist"),
    )
    assert np.array_equal(
        cached_dataset.__getitem__(0, crop_start=0)["breath"],
        dataset.__getitem__(0, crop_start=0)["breath"],
    )


def test_normalization_uses_dataset_stats_and_inverts():
    spec = np.array([[0.0, 10.0], [-5.0, 25.0]], dtype=np.float32)
    normalized = normalize_eeg_spectrogram(spec, "shhs1")
    assert normalized.min() >= -1.0 and normalized.max() <= 1.0
    stats = ALIGNED_STATS["shhs1"]
    aligned = (spec - stats["mean"]) / stats["std"] * 7.0
    assert np.allclose(denormalize_eeg_spectrogram(normalized), aligned, atol=1e-4)
    # An unknown dataset is passed through unaligned.
    passthrough = normalize_eeg_spectrogram(spec, "not-a-dataset")
    assert np.allclose(denormalize_eeg_spectrogram(passthrough), spec, atol=1e-4)


def test_preprocess_breathing_clips_and_standardizes():
    rng = np.random.default_rng(0)
    signal = rng.normal(scale=3.0, size=30 * 10 * 20)
    signal[100:120] = 500.0  # motion artefact
    processed = preprocess_breathing(signal, fs=10)
    assert processed.shape == signal.shape
    assert processed.dtype == np.float32
    assert abs(processed).max() <= 6.0


def test_load_fold_expands_visits(tmp_path):
    fold_dir = tmp_path / "allds"
    fold_dir.mkdir()
    (fold_dir / "test.0.txt").write_text(
        "shhs1/shhs1-200001 0\nmros1/mros-visit1-aa0001 1\nmgh/mgh-1234 0\n",
        encoding="utf-8",
    )
    exclude, test = load_fold(tmp_path, "allds/0")
    assert "shhs1-200001.npz" in exclude and "shhs2-200001.npz" in exclude
    assert "mros-visit1-aa0001.npz" in exclude and "mros-visit2-aa0001.npz" in exclude
    assert "mgh-1234.npz" in exclude
    assert test == {
        "shhs1/shhs1-200001.npz",
        "mros1/mros-visit1-aa0001.npz",
        "mgh/mgh-1234.npz",
    }


def test_list_recordings_applies_exclude_and_keep(tmp_path):
    for uid in ("a", "b", "c"):
        write_recording(tmp_path, "shhs1_new", uid, epochs=4)
    kept = list_recordings(
        tmp_path, "shhs1_new", "abdominal", "c4_m1_multitaper", exclude={"b.npz"}
    )
    assert [r.uid for r in kept] == ["a", "c"]
    only = list_recordings(
        tmp_path, "shhs1_new", "abdominal", "c4_m1_multitaper", keep={"c.npz"}
    )
    assert [r.uid for r in only] == ["c"]


def test_cached_motion_mask_survives_the_round_trip(tmp_path):
    """Bit-packing the mask into the cache must return the same booleans.

    A cache that loses the mask would read as artefact-free, so masking would
    quietly become a no-op for every cached recording.
    """
    cache = tmp_path / "cache"
    dataset = make_dataset(tmp_path, epochs=24, crop_len=16)
    cached_dataset = BreathEEGSpectrogramDataset(
        dataset.recordings, crop_len=16, freq_bins=FREQ_BINS, train=False,
        breath_cache_dir=str(cache), artifact_mask=True,
    )
    recording = dataset.recordings[0]
    with np.load(recording.stage_path) as handle:
        fs = handle["fs"]
        stage = handle["data"][::30] if fs == 1 else handle["data"]
    last_sleep = int(np.where((stage > 0) & (stage <= 5))[0][-1])
    data, motion = cached_dataset.preprocessed_breath(
        recording, recording.breath_path("abdominal"), last_sleep
    )
    path = cached_dataset.cache_path(recording, "abdominal")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        data=data.astype(np.float32),
        motion=np.packbits(motion),
        motion_bits=np.int64(len(data)),
        last_sleep=np.int64(last_sleep),
    )
    loaded = cached_dataset._load_cached_breath(recording, "abdominal", last_sleep)
    assert loaded is not None
    np.testing.assert_array_equal(loaded[1], motion)


def test_cache_without_a_mask_is_treated_as_a_miss(tmp_path):
    """An old cache entry has no mask; recomputing beats assuming clean."""
    cache = tmp_path / "cache"
    dataset = make_dataset(tmp_path, epochs=24, crop_len=16)
    cached_dataset = BreathEEGSpectrogramDataset(
        dataset.recordings, crop_len=16, freq_bins=FREQ_BINS, train=False,
        breath_cache_dir=str(cache), artifact_mask=True,
    )
    recording = dataset.recordings[0]
    with np.load(recording.stage_path) as handle:
        fs = handle["fs"]
        stage = handle["data"][::30] if fs == 1 else handle["data"]
    last_sleep = int(np.where((stage > 0) & (stage <= 5))[0][-1])
    data, _ = cached_dataset.preprocessed_breath(
        recording, recording.breath_path("abdominal"), last_sleep
    )
    path = cached_dataset.cache_path(recording, "abdominal")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, data=data.astype(np.float32), last_sleep=np.int64(last_sleep))
    assert cached_dataset._load_cached_breath(recording, "abdominal", last_sleep) is None


def test_empty_stage_file_is_treated_as_missing(tmp_path):
    """388 I0006 stage files hold 0 epochs; they used to trim the night to nothing."""
    write_recording(tmp_path, "shhs1_new", "rec-1", epochs=20)
    np.savez(
        tmp_path / "shhs1_new" / "stage" / "rec-1.npz",
        data=np.zeros(0, dtype=np.float32),
        fs=np.float64(1 / 30),
    )
    recordings = list_recordings(tmp_path, "shhs1_new", "abdominal", "c4_m1_multitaper")
    dataset = BreathEEGSpectrogramDataset(
        recordings, crop_len=16, freq_bins=FREQ_BINS, train=False
    )
    assert int(dataset[0]["valid_epochs"]) == 16
