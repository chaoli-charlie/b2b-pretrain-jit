"""Per-recording ECG gain removal and the ECG over-time band-correlation loss."""

import numpy as np
import torch

from b2b_jit.datasets.aligned import BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import list_recordings
from b2b_jit.datasets.signal import ECG_GAIN_TARGET_DB, ecg_gain_offset
from b2b_jit.diffusion import training_loss
from b2b_jit.perceptual import ECG_BANDS, ecg_band_correlation_loss, ecg_band_series
from tests.test_data import FREQ_BINS, write_recording
from tests.test_ecg import ECG

F, T = 256, 64


def write_ecg_db(root, uid, spec):
    (root / "shhs1_new" / ECG).mkdir(parents=True, exist_ok=True)
    np.savez(root / "shhs1_new" / ECG / f"{uid}.npz", data=spec.astype(np.float16), fs=np.float32(128))


def ecg_dataset(root, gain_norm):
    recs = list_recordings(root, "shhs1_new", "abdominal", "c4_m1_multitaper", ecg_channel=ECG)
    return BreathEEGSpectrogramDataset(recs, crop_len=16, freq_bins=FREQ_BINS, train=False,
                                       load_ecg=True, ecg_rail_mask=True, ecg_gain_norm=gain_norm)


def test_gain_offset_centres_the_median():
    spec = np.random.default_rng(0).normal(-2.0, 3.0, size=(F, 40)).astype(np.float32)
    off = ecg_gain_offset(spec)
    assert np.isclose(np.median(spec - off), ECG_GAIN_TARGET_DB, atol=1e-3)


def test_recordings_differing_only_in_gain_become_identical(tmp_path):
    rng = np.random.default_rng(1)
    base = rng.normal(-8.0, 4.0, size=(FREQ_BINS, 20)).astype(np.float32)
    for uid, gain in (("a", 0.0), ("b", 6.0)):
        write_recording(tmp_path, "shhs1_new", uid, epochs=20)
        write_ecg_db(tmp_path, uid, base + gain)
    with_norm = ecg_dataset(tmp_path, True)
    a, b = with_norm[0]["ecg"], with_norm[1]["ecg"]
    assert np.allclose(a, b, atol=5e-3)   # float16 storage
    without = ecg_dataset(tmp_path, False)
    assert not np.allclose(without[0]["ecg"], without[1]["ecg"], atol=5e-3)


def _series(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(4, 1, F, T, generator=g) * 0.3


def test_band_corr_loss_is_zero_for_perfect_and_level_shifted_predictions():
    target = _series()
    mask = torch.ones(4, 1, 1, T); w = torch.ones(4)
    perfect, _ = ecg_band_correlation_loss(target.clone(), target, mask, w)
    shifted, _ = ecg_band_correlation_loss(target + 0.4, target, mask, w)   # different gain/level
    assert float(perfect) < 1e-5 and float(shifted) < 1e-5
    scrambled, _ = ecg_band_correlation_loss(target[..., torch.randperm(T)], target, mask, w)
    assert float(scrambled) > 0.5


def test_band_corr_ignores_masked_epochs_and_has_finite_gradients():
    target = _series(1)
    pred = target.clone()
    pred[..., 40:] = 5.0 * torch.randn(4, 1, F, T - 40)  # garbage only where masked
    mask = torch.ones(4, 1, 1, T); mask[..., 40:] = 0
    value, _ = ecg_band_correlation_loss(pred, target, mask, torch.ones(4))
    assert float(value) < 1e-5
    flat = torch.zeros(4, 1, F, T, requires_grad=True)   # zero-variance prediction
    v, _ = ecg_band_correlation_loss(flat, target, torch.ones(4, 1, 1, T), torch.ones(4))
    v.backward()
    assert torch.isfinite(flat.grad).all()


def test_band_series_covers_the_right_rows():
    x = torch.zeros(1, 1, F, 2)
    f = 0.5 * (40 / 0.5) ** (torch.arange(F) / (F - 1))
    x[0, 0, (f >= 0.7) & (f <= 2.5), :] = 1.0
    assert torch.allclose(ecg_band_series(x, ECG_BANDS["hr"]), torch.ones(1, 2))


class Local(torch.nn.Module):
    def forward(self, x_t, t, breath, cond_mask):
        return 0.5 * x_t


def test_training_loss_applies_ecg_corr_only_to_ecg_target_windows():
    spec = torch.randn(8, 2, F, T).clamp(-1, 1)
    breath = torch.zeros(8, 1, T * 300)
    mask = torch.ones(8, 2, 1, T)
    torch.manual_seed(0)
    _, m, _ = training_loss(Local(), spec, breath, valid_mask=mask, exclusive_modality=True,
                            ecg_target_prob=1.0, ecg_corr_weight=0.05)
    assert "loss_ecg_corr" in m and all(f"train_ecg_corr_{b}" in m for b in ECG_BANDS)
    torch.manual_seed(0)
    _, m, _ = training_loss(Local(), spec, breath, valid_mask=mask, exclusive_modality=True,
                            ecg_target_prob=0.0, ecg_corr_weight=0.05)   # all windows target EEG
    assert "loss_ecg_corr" not in m
    short = mask.clone(); short[:, 1, :, 20:] = 0   # < 32 supervised ECG epochs
    torch.manual_seed(0)
    _, m, _ = training_loss(Local(), spec, breath, valid_mask=short, exclusive_modality=True,
                            ecg_target_prob=1.0, ecg_corr_weight=0.05)
    assert "loss_ecg_corr" not in m
