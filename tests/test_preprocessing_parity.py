"""Golden-value parity with b2b-pretrain-charlie's preprocessing.

The constants below were produced by running the ORIGINAL implementations in
``b2b-pretrain-charlie/data_p2p/aligned_dataset.py`` on the inputs constructed
here.  They exist to catch "harmless" refactors of the ported signal code: the
motion normaliser depends on ``signal_normalize`` mutating its argument in
place, and dropping that side effect shifts the breathing signal by O(1) in
clipped units without raising anything.
"""

import numpy as np

from b2b_jit.datasets.signal import (
    normalize_eeg_spectrogram,
    preprocess_breathing,
    signal_normalize,
)

BREATH_GOLDEN_HEAD = [-2.188748, 1.721749, -1.383874, -0.494134, -0.226654, -1.195043]
BREATH_GOLDEN_TAIL = [0.940872, -1.73948, 0.010559]
BREATH_GOLDEN_MEAN = -0.02744571
BREATH_GOLDEN_STD = 1.685392
EEG_GOLDEN = [[-0.23809, 0.122953, -1.0], [-0.418611, 0.664517, 1.0]]


def golden_breathing_input() -> np.ndarray:
    rng = np.random.default_rng(12345)
    raw = rng.normal(scale=3.0, size=30 * 10 * 20).astype(np.float32)
    raw[1000:1100] = 250.0  # motion artefact
    return raw


def test_breathing_matches_original_pipeline():
    processed = preprocess_breathing(golden_breathing_input(), fs=10)
    assert processed.dtype == np.float32
    assert np.allclose(processed[:6], BREATH_GOLDEN_HEAD, atol=1e-5)
    assert np.allclose(processed[-3:], BREATH_GOLDEN_TAIL, atol=1e-5)
    assert np.isclose(processed.mean(), BREATH_GOLDEN_MEAN, atol=1e-6)
    assert np.isclose(processed.std(), BREATH_GOLDEN_STD, atol=1e-5)
    assert float(np.abs(processed).max()) == 6.0  # signal_crop clip limit


def test_breathing_does_not_mutate_its_input():
    raw = golden_breathing_input()
    reference = raw.copy()
    preprocess_breathing(raw, fs=10)
    assert np.array_equal(raw, reference)


def test_signal_normalize_mutates_in_place_like_the_original():
    """This side effect is load-bearing inside detect_motion_iterative."""
    signal = np.array([1.0, 2.0, 3.0, 10.0], dtype=np.float32)
    signal_normalize(signal)
    assert np.isclose(signal.mean(), 0.0, atol=1e-6)


def test_eeg_normalization_matches_original_pipeline():
    spec = np.array([[0.0, 10.0, -30.0], [-5.0, 25.0, 60.0]], dtype=np.float64)
    assert np.allclose(
        normalize_eeg_spectrogram(spec, "shhs1"), EEG_GOLDEN, atol=1e-5
    )
