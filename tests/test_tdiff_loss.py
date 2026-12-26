import pytest
import torch
import torch.nn.functional as F

from b2b_jit.config import TrainConfig
from b2b_jit.diffusion import training_loss
from b2b_jit.perceptual import (
    band_power_correlation_loss,
    temporal_difference_loss,
)
from tests.test_model import small_model


def truthlike(batch=4, freq=64, time=128, seed=0):
    """A spectrogram with realistic slow structure plus fast fluctuation."""
    torch.manual_seed(seed)
    t = torch.linspace(0, 6, time)
    slow = torch.sin(t)[None, None, None, :].expand(batch, 1, freq, time)
    fast = torch.randn(batch, 1, freq, time) * 0.3
    return (slow + fast).clamp(-1, 1)


def smooth_time(x, k):
    ker = torch.ones(1, 1, 1, k) / k
    return F.conv2d(F.pad(x, (k // 2, k - 1 - k // 2, 0, 0), mode="replicate"), ker)


def test_perfect_prediction_is_zero_loss():
    x = truthlike()
    loss, parts = temporal_difference_loss(x, x)
    assert pytest.approx(float(loss), abs=1e-4) == 0.0
    assert pytest.approx(float(parts["tdiff_corr"]), abs=1e-4) == 1.0
    assert pytest.approx(float(parts["tdiff_scale_penalty"]), abs=1e-4) == 0.0


def test_smoothing_is_penalised_more_than_level_losses_penalise_it():
    """The whole point: this loss must react to blur that level losses ignore."""
    x = truthlike()
    blurred = smooth_time(x, 16)
    td, _ = temporal_difference_loss(blurred, x)
    level, _ = band_power_correlation_loss(blurred, x)
    assert float(td) > float(level), (float(td), float(level))
    # and it must grow with the amount of blur
    worse, _ = temporal_difference_loss(smooth_time(x, 48), x)
    assert float(worse) > float(td)


def test_flat_prediction_is_near_maximal():
    x = truthlike()
    flat = x.mean(dim=-1, keepdim=True).expand_as(x).contiguous()
    loss, parts = temporal_difference_loss(flat, x)
    assert float(loss) > 0.8
    assert float(parts["tdiff_scale_penalty"]) > 0.8   # no variation at all


def test_injected_noise_is_rejected_by_the_correlation_half():
    """Matching the magnitude of variation with wrong timing must not score well."""
    x = truthlike()
    blurred = smooth_time(x, 16)
    d_true_std = x.diff(dim=-1).std()
    jittered = blurred + torch.randn_like(blurred) * d_true_std * 0.7
    loss, parts = temporal_difference_loss(jittered, x)
    # the scale penalty is satisfied, but the correlation term is not
    assert float(parts["tdiff_scale_penalty"]) < 0.5
    assert float(parts["tdiff_corr"]) < 0.3
    assert float(loss) > 0.3


def test_constant_prediction_gives_finite_gradients():
    x = truthlike()
    pred = torch.zeros_like(x).requires_grad_(True)
    loss, _ = temporal_difference_loss(pred, x)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_padded_epochs_are_excluded():
    x = truthlike(time=64)
    pred = x.clone()
    mask = torch.ones(x.shape[0], 1, 1, 64)
    mask[..., 32:] = 0.0
    pred[..., 32:] = 99.0
    loss, _ = temporal_difference_loss(pred, x, valid_mask=mask)
    assert pytest.approx(float(loss), abs=1e-4) == 0.0


def test_linear_norm_domain_penalises_blur_more_than_log():
    """The reason for the new domain: log is nearly blind to smoothing."""
    x = truthlike()
    blurred = smooth_time(x, 32)
    log_loss, _ = band_power_correlation_loss(blurred, x, domain="log")
    lin_loss, _ = band_power_correlation_loss(blurred, x, domain="linear_norm")
    assert float(lin_loss) > float(log_loss), (float(lin_loss), float(log_loss))


def test_linear_norm_is_finite_for_out_of_range_predictions():
    """pred_x0 is unconstrained; 10 ** (2.5x) would overflow without the clamp."""
    x = truthlike()
    wild = (x * 40).requires_grad_(True)
    loss, _ = band_power_correlation_loss(wild, x, domain="linear_norm")
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(wild.grad).all()


def test_training_loss_reports_the_term():
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    eeg = torch.randn(2, 1, model.freq_bins, model.time_bins).clamp(-1, 1)
    breath = torch.randn(2, 1, model.breath_samples)
    torch.manual_seed(3)
    base, _, _ = training_loss(model, eeg, breath, cond_drop_rate=0.0)
    torch.manual_seed(3)
    total, metrics, _ = training_loss(
        model, eeg, breath, cond_drop_rate=0.0, tdiff_weight=0.5,
        tdiff_t_threshold=0.0,
    )
    assert {"loss_tdiff", "loss_tdiff_weighted", "tdiff_corr", "tdiff_scale_penalty"} <= set(metrics)
    assert pytest.approx(float(total), rel=1e-5) == float(base) + 0.5 * float(metrics["loss_tdiff"])
    total.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_config_validates_new_fields(tmp_path):
    cfg = TrainConfig(output_dir=str(tmp_path / "r"))
    cfg.update_from_mapping(
        {
            "corr_domain": "linear_norm",
            "tdiff_loss_weight": 0.01,
            "tdiff_domain": "linear_norm",
            "tdiff_t_threshold": 0.1,
        }
    )
    cfg.resolve()
    for bad in (
        {"corr_domain": "linear"},
        {"tdiff_loss_weight": -0.1},
        {"tdiff_domain": "linear"},
        {"tdiff_t_threshold": 1.0},
        {"tdiff_t_threshold": -0.1},
    ):
        broken = TrainConfig(output_dir=str(tmp_path / "r"))
        broken.update_from_mapping(bad)
        with pytest.raises(ValueError):
            broken.resolve()


def test_tdiff_domain_is_independent_of_corr_domain():
    """The regression that made the first sharp run uninterpretable: the two
    terms shared one domain flag, so testing the first difference in
    linear_norm silently moved the correlation term as well."""
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    eeg = torch.randn(2, 1, model.freq_bins, model.time_bins).clamp(-1, 1)
    breath = torch.randn(2, 1, model.breath_samples)

    def run(corr_domain, tdiff_domain):
        torch.manual_seed(3)
        _, metrics, _ = training_loss(
            model, eeg, breath, cond_drop_rate=0.0,
            corr_weight=1.0, corr_domain=corr_domain,
            tdiff_weight=1.0, tdiff_domain=tdiff_domain, tdiff_t_threshold=0.0,
        )
        return float(metrics["loss_corr"]), float(metrics["loss_tdiff"])

    corr_log, tdiff_lin = run("log", "linear_norm")
    corr_log_again, tdiff_log = run("log", "log")
    assert corr_log == pytest.approx(corr_log_again, rel=1e-6)
    assert tdiff_lin != pytest.approx(tdiff_log, rel=1e-6)


def test_tdiff_is_gated_by_its_own_threshold():
    """Ungated, the term is active where the change timing is unknowable: the
    correlation half cannot be satisfied there, leaving only 'emit variance'."""
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    eeg = torch.randn(2, 1, model.freq_bins, model.time_bins).clamp(-1, 1)
    breath = torch.randn(2, 1, model.breath_samples)
    torch.manual_seed(3)
    _, metrics, _ = training_loss(
        model, eeg, breath, cond_drop_rate=0.0, tdiff_weight=1.0,
        tdiff_t_threshold=0.999,
    )
    assert "loss_tdiff" not in metrics


def test_scale_penalty_is_bounded_when_the_target_barely_varies():
    """What actually sank the sharp run: (std_pred / std_true - 1) ** 2 with
    std_true floored at 1e-6 reached 8.5e4 on a single window, so one degenerate
    sample outvoted the batch through a nominally 0.01-weighted term."""
    x = truthlike()
    constant = torch.full_like(x, 0.2)          # a target with no variation at all
    wild = truthlike(seed=7)                     # a prediction with plenty
    loss, parts = temporal_difference_loss(wild, constant, domain="linear_norm")
    assert float(parts["tdiff_scale_penalty"]) < 25.0, float(parts["tdiff_scale_penalty"])
    assert torch.isfinite(loss)


def test_scale_penalty_is_symmetric_in_log_space():
    """2x too smooth must cost what 2x too variable costs. The squared bare
    ratio charged 0.25 against 1.0 for the same factor-of-two error, so the
    term pushed hardest against overshoot -- the opposite of its purpose."""
    x = truthlike()
    mean = x.mean(dim=-1, keepdim=True)
    half = mean + (x - mean) * 0.5
    double = mean + (x - mean) * 2.0
    _, too_smooth = temporal_difference_loss(half, x)
    _, too_wild = temporal_difference_loss(double, x)
    assert float(too_smooth["tdiff_scale_penalty"]) == pytest.approx(
        float(too_wild["tdiff_scale_penalty"]), rel=0.05
    )
    # and the signed diagnostic must say which way each one is wrong
    assert float(too_smooth["tdiff_log_ratio"]) < -0.5
    assert float(too_wild["tdiff_log_ratio"]) > 0.5


def test_out_of_range_predictions_still_pass_gradient():
    """The hard clamp zeroed the gradient exactly where the penalty was largest:
    sharp-patch256 logged scale penalties of 8.5e4 at grad_norm 0.07."""
    x = truthlike()
    wild = (x * 6.0).detach().requires_grad_(True)
    loss, _ = temporal_difference_loss(wild, x, domain="linear_norm")
    loss.backward()
    assert torch.isfinite(wild.grad).all()
    assert float(wild.grad.abs().sum()) > 0.0


def test_diagnostic_matches_the_loss_on_a_perfect_prediction():
    """The diagnostic must be reading the same quantity the loss optimises, or
    its verdict cannot be trusted to decide whether to spend a training run."""
    from scripts.tdiff_diagnostic import first_difference_stats

    x = truthlike(time=64)
    mask = torch.ones(x.shape[0], 1, 1, 64)
    stats = first_difference_stats(x, x, mask, "linear_norm")
    for ratio, corr in stats.values():
        assert float(ratio.median()) == pytest.approx(1.0, abs=1e-3)
        assert float(corr.median()) == pytest.approx(1.0, abs=1e-3)

    # and it must register blur as a ratio below 1, in the direction the
    # docstring's decision rule assumes
    blurred = smooth_time(x, 16)
    stats = first_difference_stats(blurred, x, mask, "linear_norm")
    for ratio, _ in stats.values():
        assert float(ratio.median()) < 0.6
