import pytest
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.diffusion import training_loss
from b2b_jit.perceptual import TRAIN_BANDS, band_power_correlation_loss
from tests.test_model import small_model


def spectrogram(batch=3, freq=64, time=48, seed=0):
    torch.manual_seed(seed)
    return (torch.rand(batch, 1, freq, time) * 2 - 1)


def test_perfect_prediction_gives_zero_loss():
    target = spectrogram()
    loss, bands = band_power_correlation_loss(target, target)
    assert pytest.approx(float(loss), abs=1e-4) == 0.0
    assert set(bands) == set(TRAIN_BANDS)
    for value in bands.values():
        assert pytest.approx(float(value), abs=1e-4) == 1.0


def test_loss_is_invariant_to_scale_and_shift():
    """Correlation constrains shape, not level - so this must be ~0 loss."""
    target = spectrogram()
    rescaled = target * 2.0 + 5.0
    loss, _ = band_power_correlation_loss(rescaled, target)
    assert pytest.approx(float(loss), abs=1e-4) == 0.0


def test_uncorrelated_prediction_gives_loss_near_one():
    target = spectrogram(seed=1)
    other = spectrogram(seed=2)
    loss, _ = band_power_correlation_loss(other, target)
    assert 0.5 < float(loss) < 1.5


def test_gradient_flows_to_the_prediction():
    target = spectrogram()
    pred = (target * 0.5).clone().requires_grad_(True)
    loss, _ = band_power_correlation_loss(pred, target)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert float(pred.grad.abs().sum()) > 0


def test_constant_prediction_stays_finite():
    """Zero-variance predictions must not produce NaN through the denominator."""
    target = spectrogram()
    pred = torch.zeros_like(target).requires_grad_(True)
    loss, bands = band_power_correlation_loss(pred, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_padded_epochs_are_excluded():
    target = spectrogram(time=32)
    pred = target.clone()
    mask = torch.ones(target.shape[0], 1, 1, 32)
    mask[:, :, :, 16:] = 0.0
    pred[..., 16:] = 99.0  # garbage only in masked-out columns
    loss, _ = band_power_correlation_loss(pred, target, valid_mask=mask)
    assert pytest.approx(float(loss), abs=1e-4) == 0.0


def test_train_bands_match_the_eval_definition():
    """The loss and the metric must not drift apart."""
    from b2b_jit.online_eval import BANDS, SPECTROGRAM_FMAX

    from b2b_jit.perceptual import TRAIN_SPECTROGRAM_FMAX

    assert TRAIN_BANDS == BANDS
    assert TRAIN_SPECTROGRAM_FMAX == SPECTROGRAM_FMAX


def test_training_loss_reports_and_adds_the_term():
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    eeg = torch.randn(2, 1, model.freq_bins, model.time_bins).clamp(-1, 1)
    breath = torch.randn(2, 1, model.breath_samples)

    torch.manual_seed(5)
    base, _, _ = training_loss(model, eeg, breath, cond_drop_rate=0.0)
    torch.manual_seed(5)
    total, metrics, _ = training_loss(
        model, eeg, breath, cond_drop_rate=0.0, corr_weight=0.5
    )
    assert "loss_corr" in metrics and "loss_corr_weighted" in metrics
    assert "train_corr_delta" in metrics
    assert pytest.approx(float(total), rel=1e-5) == float(base) + 0.5 * float(
        metrics["loss_corr"]
    )
    total.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_config_validates_corr_fields(tmp_path):
    cfg = TrainConfig(output_dir=str(tmp_path / "r"))
    cfg.update_from_mapping({"corr_loss_weight": 0.5, "corr_t_threshold": 0.1})
    cfg.resolve()
    for bad in ({"corr_loss_weight": -1.0}, {"corr_t_threshold": 1.0}):
        broken = TrainConfig(output_dir=str(tmp_path / "r"))
        broken.update_from_mapping(bad)
        with pytest.raises(ValueError):
            broken.resolve()
