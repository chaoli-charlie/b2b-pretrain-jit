"""Shared breathing encoder + separate EEG / HRV decoders, and the no-bottleneck breathing embed."""

import pytest
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.diffusion import training_loss
from b2b_jit.model import (Breath2EEGDenoiser, BottleneckBreathEmbed, DirectBreathEmbed,
                           DualDecoderDenoiser)
from b2b_jit.probe.encoder import ProbeEncoder
from b2b_jit.train import build_model, freeze_known_unused_parameters

SMALL = dict(freq_bins=64, time_bins=32, patch_freq=16, patch_time=8, breath_patch_epochs=2,
             hidden_size=64, depth_double=2, hrv_decoder_depth=1, breath_preamble_depth=1,
             num_heads=2, head_dim=16, mlp_ratio=2.0, pca_channels=8, attention_impl="einsum",
             final_layer_zero=False)


def dual(**kw):
    return DualDecoderDenoiser(**{**SMALL, **kw})


def inputs(model, b=2):
    torch.manual_seed(0)
    return (torch.randn(b, 2, model.freq_bins, model.time_bins), torch.rand(b),
            torch.randn(b, 1, model.breath_samples))


def test_forward_shape_and_direct_breath_embed():
    m = dual()
    x, t, br = inputs(m)
    assert m(x, t, br).shape == x.shape
    assert (m.grid_freq, m.grid_time) == (4, 4)
    assert isinstance(m.breath_embed, DirectBreathEmbed)
    assert isinstance(dual(breath_bottleneck=True).breath_embed, BottleneckBreathEmbed)


def test_single_model_can_drop_the_breathing_bottleneck():
    kw = {k: v for k, v in SMALL.items() if k != "hrv_decoder_depth"}
    m = Breath2EEGDenoiser(**kw, breath_bottleneck=False)
    assert isinstance(m.breath_embed, DirectBreathEmbed)
    x = torch.randn(2, 1, 64, 32)
    assert m(x, torch.rand(2), torch.randn(2, 1, m.breath_samples)).shape == x.shape


def test_decoders_never_see_each_others_channel():
    m = dual().eval()
    x, t, br = inputs(m)
    base = m(x, t, br)
    x2 = x.clone(); x2[:, 1] = torch.randn_like(x2[:, 1]) * 5     # change only HRV input
    out = m(x2, t, br)
    assert torch.allclose(out[:, 0], base[:, 0], atol=1e-5) and not torch.allclose(out[:, 1], base[:, 1])
    x3 = x.clone(); x3[:, 0] = torch.randn_like(x3[:, 0]) * 5     # change only EEG input
    out = m(x3, t, br)
    assert torch.allclose(out[:, 1], base[:, 1], atol=1e-5)


def test_encoder_is_timestep_free():
    m = dual().eval()
    _, _, br = inputs(m)
    assert torch.allclose(m.encode_breath(br), m.encode_breath(br))
    # the encoder takes no t at all; both decoders condition on the same tokens
    assert "t" not in m.encode_breath.__code__.co_varnames[: m.encode_breath.__code__.co_argcount]


def test_training_loss_trains_both_decoders_and_the_encoder_every_window():
    m = dual()
    frozen = freeze_known_unused_parameters(m)
    assert frozen and all(".blocks." in n for n in frozen)
    x, _, br = inputs(m, b=4)
    mask = torch.ones(4, 2, 1, m.time_bins)
    mask[0, 1] = 0                                   # a window without HRV still trains EEG
    loss, metrics, _ = training_loss(m, x.clamp(-1, 1), br, valid_mask=mask, cond_drop_rate=0.0)
    loss.backward()
    trainable = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    missing = [n for n, p in trainable if p.grad is None]
    assert not missing, missing[:5]                  # DDP-safe: every trainable param gets a grad
    assert "ecg_target_frac" not in metrics and "loss_ecg" in metrics and "loss_eeg" in metrics
    enc_grad = m.breath_blocks[0].qkv.weight.grad.abs().sum()
    assert enc_grad > 0


def test_probe_taps_on_the_dual_model():
    cfg = TrainConfig()
    cfg.update_from_mapping(dict(freq_bins=64, crop_len=32, eeg_patch_freq=16, eeg_patch_time=8,
                                 hidden_size=64, num_heads=2, head_dim=16, ecg_channel="hrv_spectrograms",
                                 model_arch="dual_decoder"))
    m = dual().eval()
    br = torch.randn(3, 1, m.breath_samples)
    pre = ProbeEncoder(m, cfg, tap="preamble")(br)
    assert pre.shape == (3, m.breath_seq_len, 64)
    assert torch.allclose(pre, m.encode_breath(br), atol=1e-6)
    joint = ProbeEncoder(m, cfg, tap="joint_breath")(br)
    assert joint.shape == pre.shape and not torch.allclose(joint, pre)


def test_config_builds_dual_and_rejects_bad_combinations():
    cfg = TrainConfig()
    cfg.update_from_mapping(dict(model_arch="dual_decoder", ecg_channel="hrv_spectrograms",
                                 ecg_kind="hrv", exclusive_modality_training=False,
                                 breath_bottleneck=False, attention_impl="einsum"))
    cfg.resolve()
    assert isinstance(build_model(cfg), DualDecoderDenoiser)
    bad = TrainConfig(); bad.update_from_mapping(dict(model_arch="dual_decoder", ecg_channel=""))
    with pytest.raises(ValueError):
        bad.resolve()
    bad = TrainConfig(); bad.update_from_mapping(dict(model_arch="dual_decoder", ecg_channel="x",
                                                      exclusive_modality_training=True))
    with pytest.raises(ValueError):
        bad.resolve()
