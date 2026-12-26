import pytest
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.diffusion import training_loss
from b2b_jit.perceptual import perceptual_gate
from tests.test_model import small_model


class CountingLPIPS(torch.nn.Module):
    """Stand-in with the SpectrogramLPIPS interface (no VGG download in tests)."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, pred, target, weights=None):
        self.calls += 1
        distance = (pred - target).abs().mean(dim=(1, 2, 3))
        if weights is None:
            return distance.mean()
        return (distance * weights.to(distance.dtype)).mean()


def test_gate_selects_and_renormalises():
    t = torch.tensor([0.05, 0.2, 0.9])
    gate = perceptual_gate(t, 0.1)
    assert gate.tolist() == [0.0, 1.5, 1.5]
    assert pytest.approx(float(gate.mean()), abs=1e-6) == 1.0


def test_gate_returns_none_when_nothing_qualifies():
    assert perceptual_gate(torch.tensor([0.01, 0.02]), 0.1) is None


def test_gate_excludes_padded_windows():
    t = torch.tensor([0.5, 0.5, 0.5])
    gate = perceptual_gate(t, 0.1, torch.tensor([1.0, 0.0, 1.0]))
    assert gate.tolist() == [1.5, 0.0, 1.5]


def test_gate_disabled_passes_everything():
    gate = perceptual_gate(torch.tensor([0.01, 0.9]), 0.0)
    assert gate.tolist() == [1.0, 1.0]


def batch(model, size=2):
    eeg = torch.randn(size, 1, model.freq_bins, model.time_bins).clamp(-1, 1)
    breath = torch.randn(size, 1, model.breath_samples)
    return eeg, breath


def test_perceptual_term_adds_to_loss_and_metrics():
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    eeg, breath = batch(model)
    perceptual = CountingLPIPS()

    torch.manual_seed(7)
    base, base_metrics, _ = training_loss(model, eeg, breath, cond_drop_rate=0.0)
    torch.manual_seed(7)
    total, metrics, _ = training_loss(
        model, eeg, breath, cond_drop_rate=0.0,
        perceptual=perceptual, perceptual_weight=0.5, percept_t_threshold=0.0,
    )
    assert perceptual.calls == 1
    assert "loss_lpips" in metrics and "loss_lpips_weighted" in metrics
    # the diffusion component is reported unchanged; the total grows
    assert pytest.approx(float(metrics["loss_diffusion"]), rel=1e-5) == float(base)
    assert float(total) > float(base)
    assert pytest.approx(float(total), rel=1e-5) == float(base) + 0.5 * float(
        metrics["loss_lpips"]
    )
    total.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_perceptual_skipped_when_gate_rejects_every_sample():
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    eeg, breath = batch(model)
    perceptual = CountingLPIPS()
    # threshold above any possible t -> the term must not be applied at all
    _, metrics, _ = training_loss(
        model, eeg, breath, cond_drop_rate=0.0,
        perceptual=perceptual, perceptual_weight=1.0, percept_t_threshold=0.999999,
    )
    assert perceptual.calls == 0
    assert "loss_lpips" not in metrics


def test_config_validates_perceptual_fields(tmp_path):
    cfg = TrainConfig(output_dir=str(tmp_path / "run"))
    cfg.update_from_mapping({"lpips_weight": 0.1, "percept_t_threshold": 0.1})
    cfg.resolve()
    for bad in ({"lpips_weight": -1.0}, {"percept_t_threshold": 1.0},
                {"lpips_weight": 0.1, "lpips_net": "resnet"}):
        broken = TrainConfig(output_dir=str(tmp_path / "run"))
        broken.update_from_mapping(bad)
        with pytest.raises(ValueError):
            broken.resolve()


# ---------------------------------------------------------------------------
# b2b-comparable metric definitions
# ---------------------------------------------------------------------------

def test_b2b_bandpower_corr_is_one_for_perfect_prediction():
    from b2b_jit.online_eval import b2b_bandpower_corr

    torch.manual_seed(0)
    target = torch.rand(3, 1, 64, 32) * 2 - 1
    mask = torch.ones(3, 1, 1, 32)
    for band in ("delta", "beta"):
        value = b2b_bandpower_corr(target, target, mask, band)
        assert pytest.approx(float(value), abs=1e-4) == 1.0


def test_b2b_bandpower_corr_uses_linear_power_not_log():
    """The linear-power definition must differ from correlating mean dB."""
    from b2b_jit.online_eval import _band_correlation, b2b_bandpower_corr

    torch.manual_seed(1)
    target = (torch.rand(4, 1, 64, 64) * 2 - 1)
    # a prediction that preserves ordering but compresses dynamics: log- and
    # linear-domain correlations respond differently to this
    generated = (target * 0.4 + 0.2).clamp(-1, 1)
    mask = torch.ones(4, 1, 1, 64)
    linear = float(b2b_bandpower_corr(generated, target, mask, "beta"))
    log_domain = float(_band_correlation(generated, target, mask, "beta"))
    assert -1.001 <= linear <= 1.001 and -1.001 <= log_domain <= 1.001
    assert abs(linear - log_domain) > 1e-6, "definitions collapsed to the same value"


def test_b2b_bandpower_corr_normalized_differs_from_absolute():
    from b2b_jit.online_eval import b2b_bandpower_corr

    torch.manual_seed(2)
    target = torch.rand(3, 1, 64, 48) * 2 - 1
    generated = torch.rand(3, 1, 64, 48) * 2 - 1
    mask = torch.ones(3, 1, 1, 48)
    absolute = float(b2b_bandpower_corr(generated, target, mask, "delta"))
    relative = float(b2b_bandpower_corr(generated, target, mask, "delta", normalized=True))
    assert absolute != relative


def test_b2b_pixel_corr_perfect_and_masked():
    from b2b_jit.online_eval import b2b_pixel_corr

    torch.manual_seed(3)
    target = torch.rand(2, 1, 32, 16) * 2 - 1
    mask = torch.ones(2, 1, 1, 16)
    assert pytest.approx(float(b2b_pixel_corr(target, target, mask)), abs=1e-4) == 1.0
    # padding must not contribute: corrupting masked-out columns changes nothing
    mask[:, :, :, 8:] = 0.0
    reference = float(b2b_pixel_corr(target * 0.5, target, mask))
    corrupted = target.clone()
    corrupted[..., 8:] = 99.0
    assert pytest.approx(
        float(b2b_pixel_corr(corrupted * 0.5, target, mask)), abs=1e-5
    ) == reference


def test_b2b_exponent_recovers_decibels():
    """10 ** (x * 2.5 + 0.5) must equal 10 ** (dB / 10) under our normalisation."""
    from b2b_jit.datasets.signal import EEG_DB_MAX, EEG_DB_MIN, normalize_eeg_spectrogram
    import numpy as np

    db = np.array([[-20.0, 0.0, 12.5, 30.0]], dtype=np.float64)
    x = normalize_eeg_spectrogram(db, "not-a-dataset")
    linear_b2b = 10.0 ** (x.astype(np.float64) * 2.5 + 0.5)
    linear_true = 10.0 ** (np.clip(db, EEG_DB_MIN, EEG_DB_MAX) / 10.0)
    assert np.allclose(linear_b2b, linear_true, rtol=1e-5)
