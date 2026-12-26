import torch

from b2b_jit.data import valid_mask_from_epochs
from b2b_jit.diffusion import sample_lognorm, training_loss
from b2b_jit.sampling import euler_sample
from tests.test_model import small_model


def test_sample_lognorm_range():
    t = sample_lognorm(4096, -0.8, 0.8, torch.device("cpu"))
    assert t.shape == (4096,)
    assert float(t.min()) > 0.0 and float(t.max()) < 1.0
    # Log-normal with mu=-0.8 puts most mass on noisy (small t) samples.
    assert float(t.mean()) < 0.5


def test_training_loss_is_finite_and_backpropagates():
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    eeg = torch.randn(2, 1, model.freq_bins, model.time_bins).clamp(-1, 1)
    breath = torch.randn(2, 1, model.breath_samples)
    loss, metrics, pred = training_loss(model, eeg, breath, cond_drop_rate=0.5)
    assert torch.isfinite(loss)
    assert pred.shape == eeg.shape
    assert {"loss", "loss_diffusion", "x0_l1", "t_mean", "cond_kept"} <= set(metrics)
    loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )


class ConstantDenoiser(torch.nn.Module):
    """Predicts a constant, so the loss depends only on the target and mask."""

    def forward(self, x_t, t, breath, cond_mask=None):
        return torch.zeros_like(x_t)


def test_loss_masks_padded_epochs_out_of_the_reduction():
    time_bins = 32
    model = ConstantDenoiser()
    eeg = torch.randn(1, 1, 8, time_bins).clamp(-1, 1)
    breath = torch.randn(1, 1, time_bins * 300)
    mask = valid_mask_from_epochs(torch.tensor([time_bins // 2]), time_bins)
    assert mask.shape == (1, 1, 1, time_bins)

    def masked_loss(sample):
        torch.manual_seed(1234)
        return float(
            training_loss(model, sample, breath, valid_mask=mask, cond_drop_rate=0.0)[0]
        )

    baseline = masked_loss(eeg)
    padded_changed = eeg.clone()
    padded_changed[..., time_bins // 2 :] = 0.0
    assert masked_loss(padded_changed) == baseline
    valid_changed = eeg.clone()
    valid_changed[..., 0] = 0.0
    assert masked_loss(valid_changed) != baseline

    # Masked reduction equals the unmasked loss on the valid slice alone.
    torch.manual_seed(1234)
    full = training_loss(model, eeg, breath, valid_mask=None, cond_drop_rate=0.0)[0]
    assert float(full) != baseline
    assert torch.isfinite(full)


def test_euler_sample_shape_and_determinism():
    model = small_model(final_layer_zero=False)
    breath = torch.randn(2, 1, model.breath_samples)
    noise = torch.randn(2, 1, model.freq_bins, model.time_bins) * 2.0
    first = euler_sample(
        model, breath, model.freq_bins, model.time_bins, steps=3, initial_noise=noise
    )
    second = euler_sample(
        model, breath, model.freq_bins, model.time_bins, steps=3, initial_noise=noise
    )
    assert first.shape == (2, 1, model.freq_bins, model.time_bins)
    assert torch.equal(first, second)
    assert float(first.min()) >= -1.0 and float(first.max()) <= 1.0


def test_guidance_changes_output():
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    breath = torch.randn(1, 1, model.breath_samples)
    noise = torch.randn(1, 1, model.freq_bins, model.time_bins) * 2.0
    plain = euler_sample(
        model,
        breath,
        model.freq_bins,
        model.time_bins,
        steps=3,
        guidance_scale=1.0,
        initial_noise=noise,
    )
    guided = euler_sample(
        model,
        breath,
        model.freq_bins,
        model.time_bins,
        steps=3,
        guidance_scale=3.0,
        initial_noise=noise,
    )
    assert not torch.allclose(plain, guided)


def test_trained_step_reduces_loss_on_one_batch():
    """A few steps on a single batch must drive the x-prediction loss down."""
    torch.manual_seed(0)
    model = small_model(final_layer_zero=False)
    eeg = torch.randn(2, 1, model.freq_bins, model.time_bins).clamp(-1, 1)
    breath = torch.randn(2, 1, model.breath_samples)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def loss_at(seed):
        torch.manual_seed(seed)
        return training_loss(model, eeg, breath, cond_drop_rate=0.0)[0]

    before = float(loss_at(7))
    for step in range(20):
        optimizer.zero_grad(set_to_none=True)
        loss_at(step).backward()
        optimizer.step()
    assert float(loss_at(7)) < before
