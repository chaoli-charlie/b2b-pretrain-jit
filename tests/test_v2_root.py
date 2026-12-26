"""v2_data_root: fixed re-extractions override originals per file, with fallback."""

import numpy as np

from b2b_jit.datasets.aligned import BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import list_recordings
from tests.test_data import FREQ_BINS, write_recording


def write_v2(v2_root, uid, channel, data, fs=10):
    folder = v2_root / "shhs1_new" / channel
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{uid}.npz", data=data, fs=np.int64(fs))


def listing(root, v2_root=None):
    return list_recordings(
        root, "shhs1_new", "abdominal", "c4_m1_multitaper", v2_root=v2_root
    )


def test_without_v2_root_nothing_changes(tmp_path):
    write_recording(tmp_path / "data", "shhs1_new", "a", epochs=20)
    rec = listing(tmp_path / "data")[0]
    assert rec.v2_dir is None
    assert rec.breath_path("abdominal") == tmp_path / "data/shhs1_new/abdominal/a.npz"


def test_v2_breathing_wins_and_missing_files_fall_back(tmp_path):
    root, v2 = tmp_path / "data", tmp_path / "v2"
    for uid in ("a", "b"):
        write_recording(root, "shhs1_new", uid, epochs=20)
    write_v2(v2, "a", "abdominal", np.zeros(20 * 300, np.float32))
    recs = {r.uid: r for r in listing(root, v2)}
    assert recs["a"].breath_path("abdominal") == v2 / "shhs1_new/abdominal/a.npz"
    assert recs["a"].is_v2(recs["a"].breath_path("abdominal"))
    # b has no v2 file, and a has no v2 thorax: both fall back
    assert recs["b"].breath_path("abdominal") == root / "shhs1_new/abdominal/b.npz"
    assert recs["a"].breath_path("thorax") == root / "shhs1_new/thorax/a.npz"
    # EEG was not re-extracted: original
    assert recs["a"].eeg_path == root / "shhs1_new/c4_m1_multitaper/a.npz"


def test_v2_eeg_is_used_per_file(tmp_path):
    root, v2 = tmp_path / "data", tmp_path / "v2"
    write_recording(root, "shhs1_new", "a", epochs=20)
    spec = np.full((FREQ_BINS, 20), 5.0, dtype=np.float32)
    folder = v2 / "shhs1_new" / "c4_m1_multitaper"
    folder.mkdir(parents=True)
    np.savez(folder / "a.npz", data=spec)
    rec = listing(root, v2)[0]
    assert rec.eeg_path == folder / "a.npz"


def test_recording_only_in_v2_is_listed(tmp_path):
    """e.g. an S0001 512 Hz session that errored in the original extraction."""
    root, v2 = tmp_path / "data", tmp_path / "v2"
    write_recording(root, "shhs1_new", "a", epochs=20)
    write_v2(v2, "new", "abdominal", np.zeros(20 * 300, np.float32))
    folder = v2 / "shhs1_new" / "c4_m1_multitaper"
    folder.mkdir(parents=True)
    np.savez(folder / "new.npz", data=np.zeros((FREQ_BINS, 20), np.float32))
    assert sorted(r.uid for r in listing(root, v2)) == ["a", "new"]


def test_dataset_reads_the_v2_trace_and_keys_its_cache_separately(tmp_path):
    root, v2 = tmp_path / "data", tmp_path / "v2"
    write_recording(root, "shhs1_new", "a", epochs=20)
    marker = np.sin(np.arange(20 * 300) / 7.0).astype(np.float32)
    write_v2(v2, "a", "abdominal", marker)
    cache = tmp_path / "cache"
    ds = BreathEEGSpectrogramDataset(
        listing(root, v2), crop_len=16, freq_bins=FREQ_BINS, train=False,
        breath_cache_dir=str(cache),
    )
    # a stale cache entry under the ORIGINAL channel key must not be served
    stale = ds.cache_path(ds.recordings[0], "abdominal")
    stale.parent.mkdir(parents=True)
    np.savez(stale, data=np.zeros(20 * 300, np.float32), last_sleep=np.int64(19))
    breath = ds[0]["breath"][0]
    assert breath.std() > 0.5  # the v2 sine, preprocessed; not the zero cache
    no_v2 = BreathEEGSpectrogramDataset(
        listing(root), crop_len=16, freq_bins=FREQ_BINS, train=False
    )[0]["breath"][0]
    assert not np.allclose(breath, no_v2)
