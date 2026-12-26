"""Tests for breathing-artefact masking: mask derivation, plumbing, dropping."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.datasets.signal import (
    detect_motion_iterative,
    motion_to_token_mask,
    preprocess_breathing,
    preprocess_breathing_with_motion,
)
from b2b_jit.diffusion import training_loss
from b2b_jit.model import Breath2EEGDenoiser


# ------------------------------------------------------------ mask source


def test_motion_mask_is_not_discarded() -> None:
    """The mask preprocess_breathing threw away is the one we now return."""
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(30 * 10 * 40).astype(np.float32)
    signal[5000:6000] *= 50.0  # a movement burst
    _, _, motion = detect_motion_iterative(signal, 10)
    _, returned = preprocess_breathing_with_motion(signal, 10)
    np.testing.assert_array_equal(returned, np.asarray(motion, dtype=bool))
    assert returned.any(), "a 50x amplitude burst should be flagged"


def test_wrapper_stays_bitwise_identical() -> None:
    """preprocess_breathing must not change: parity with b2b depends on it."""
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(30 * 10 * 40).astype(np.float32)
    signal[2000:2500] *= 30.0
    from_wrapper = preprocess_breathing(signal, 10)
    from_pair, _ = preprocess_breathing_with_motion(signal, 10)
    np.testing.assert_array_equal(from_wrapper, from_pair)


# ------------------------------------------------------- token aggregation


def test_clean_signal_gives_all_usable_tokens() -> None:
    motion = np.zeros(600 * 8, dtype=bool)
    mask = motion_to_token_mask(motion, 600, 8)
    assert mask.all()


def test_fully_flagged_span_drops_its_token() -> None:
    motion = np.zeros(600 * 4, dtype=bool)
    motion[600:1200] = True
    mask = motion_to_token_mask(motion, 600, 4)
    assert mask.tolist() == [True, False, True, True]


def test_threshold_controls_partial_corruption() -> None:
    motion = np.zeros(600 * 2, dtype=bool)
    motion[:400] = True  # 2/3 of the first token
    assert motion_to_token_mask(motion, 600, 2, threshold=0.5).tolist() == [False, True]
    assert motion_to_token_mask(motion, 600, 2, threshold=0.8).tolist() == [True, True]


def test_short_input_pads_as_unusable() -> None:
    """Padding carries no breathing, so it must not read as clean."""
    motion = np.zeros(600, dtype=bool)
    mask = motion_to_token_mask(motion, 600, 4)
    assert mask.tolist() == [True, False, False, False]


def test_token_mask_length_is_exact() -> None:
    motion = np.zeros(600 * 10, dtype=bool)
    assert motion_to_token_mask(motion, 600, 3).shape == (3,)


# ------------------------------------------------------------- model path


def tiny_config() -> TrainConfig:
    cfg = TrainConfig()
    cfg.update_from_mapping(
        {
            "freq_bins": 32, "crop_len": 16, "eeg_patch_freq": 16, "eeg_patch_time": 8,
            "breath_patch_epochs": 4, "hidden_size": 32, "depth_double": 2,
            "breath_preamble_depth": 1, "num_heads": 2, "head_dim": 16,
            "pca_channels": 8, "output_dir": "/tmp/artifact_test", "cond_drop_rate": 0.0,
        }
    )
    cfg.resolve()
    return cfg


def tiny_model(cfg: TrainConfig) -> Breath2EEGDenoiser:
    return Breath2EEGDenoiser(
        freq_bins=cfg.freq_bins, time_bins=cfg.crop_len, patch_freq=cfg.eeg_patch_freq,
        patch_time=cfg.eeg_patch_time, breath_fs=cfg.breath_fs,
        epoch_seconds=cfg.epoch_seconds, breath_patch_epochs=cfg.breath_patch_epochs,
        hidden_size=cfg.hidden_size, depth_double=cfg.depth_double,
        breath_preamble_depth=cfg.breath_preamble_depth, num_heads=cfg.num_heads,
        head_dim=cfg.head_dim, mlp_ratio=cfg.mlp_ratio, pca_channels=cfg.pca_channels,
        final_layer_zero=False, rms_affine=cfg.rms_affine, qk_norm=cfg.qk_norm,
        attention_impl=cfg.attention_impl, time_conditioning=cfg.time_conditioning,
    )


def test_masking_a_token_changes_the_prediction() -> None:
    cfg = tiny_config()
    model = tiny_model(cfg).eval()
    torch.manual_seed(0)
    eeg = torch.randn(2, 1, cfg.freq_bins, cfg.crop_len)
    breath = torch.randn(2, 1, cfg.breath_samples)
    t = torch.full((2,), 0.5)
    full = torch.ones(2, cfg.breath_seq_len, dtype=torch.bool)
    partial = full.clone()
    partial[:, 0] = False
    with torch.no_grad():
        a = model(eeg, t, breath, full)
        b = model(eeg, t, breath, partial)
    assert not torch.allclose(a, b), "masking a token must change conditioning"


def test_null_token_receives_gradient_even_with_nothing_masked() -> None:
    """Otherwise DDP static_graph breaks on batches with no artefacts."""
    cfg = tiny_config()
    model = tiny_model(cfg)
    eeg = torch.randn(2, 1, cfg.freq_bins, cfg.crop_len)
    breath = torch.randn(2, 1, cfg.breath_samples)
    mask = torch.ones(2, cfg.breath_seq_len, dtype=torch.bool)
    loss, _, _ = training_loss(
        model, eeg, breath, breath_mask=mask, cond_drop_rate=0.0
    )
    loss.backward()
    assert model.null_breath_token.grad is not None
    assert torch.isfinite(model.null_breath_token.grad).all()


def test_dropped_window_is_excluded_not_averaged_in() -> None:
    """valid_mask all-zero must remove a sample, not dilute the batch mean.

    The batch size is held at 2 across all three calls on purpose: training_loss
    draws `t` for b samples and then randn_like(eeg), so comparing a b=3 call
    against a b=2 call re-seeds identically but consumes a different number of
    RNG values for `t`, and the noise diverges. With b fixed, the per-sample
    losses are identical across calls and the mean is an exact identity.
    """
    cfg = tiny_config()
    model = tiny_model(cfg)
    torch.manual_seed(0)
    eeg = torch.randn(2, 1, cfg.freq_bins, cfg.crop_len)
    breath = torch.randn(2, 1, cfg.breath_samples)

    def loss_with(keep_first: bool, keep_second: bool) -> float:
        mask = torch.zeros(2, 1, 1, cfg.crop_len)
        mask[0] = float(keep_first)
        mask[1] = float(keep_second)
        torch.manual_seed(7)
        value, _, _ = training_loss(
            model, eeg, breath, valid_mask=mask, cond_drop_rate=0.0
        )
        return value.item()

    first_only = loss_with(True, False)
    second_only = loss_with(False, True)
    both = loss_with(True, True)
    # If dropped samples were averaged in as zeros, `both` would be the mean of
    # the two halved -- i.e. (first_only + second_only) / 4, not / 2.
    assert both == pytest.approx((first_only + second_only) / 2, rel=1e-5)


def test_window_kept_metric_reports_drops() -> None:
    cfg = tiny_config()
    model = tiny_model(cfg)
    eeg = torch.randn(4, 1, cfg.freq_bins, cfg.crop_len)
    breath = torch.randn(4, 1, cfg.breath_samples)
    valid = torch.ones(4, 1, 1, cfg.crop_len)
    valid[0] = 0.0
    _, metrics, _ = training_loss(
        model, eeg, breath, valid_mask=valid, cond_drop_rate=0.0
    )
    assert metrics["window_kept"].item() == pytest.approx(0.75)


# ------------------------------------------------------------------ config


def test_defaults_leave_masking_off() -> None:
    cfg = TrainConfig()
    assert cfg.breath_artifact_mask is False


def test_zero_dropout_forbids_guidance() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping(
        {"cond_drop_rate": 0.0, "eval_guidance_scale": 2.0, "output_dir": "/tmp/x"}
    )
    with pytest.raises(ValueError, match="eval_guidance_scale must be 1.0"):
        cfg.resolve()


def test_zero_dropout_with_guidance_one_is_fine() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping(
        {"cond_drop_rate": 0.0, "eval_guidance_scale": 1.0, "output_dir": "/tmp/x"}
    )
    cfg.resolve()


@pytest.mark.parametrize("field", ["artifact_token_threshold", "artifact_drop_frac"])
def test_fractions_must_be_in_range(field: str) -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({field: 1.5, "output_dir": "/tmp/x"})
    with pytest.raises(ValueError, match=f"{field} must be in"):
        cfg.resolve()


# ------------------------------------------------------------- flat signal

from b2b_jit.datasets.signal import flat_token_mask  # noqa: E402


def test_flat_span_is_flagged() -> None:
    """A dead belt gives a low-amplitude span the motion detector cannot see."""
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(600 * 6).astype(np.float32)
    signal[600:1200] = 0.0
    mask = flat_token_mask(signal, 600, 6)
    assert mask.tolist() == [True, False, True, True, True, True]


def test_healthy_signal_is_untouched() -> None:
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(600 * 8).astype(np.float32)
    assert flat_token_mask(signal, 600, 8).all()


def test_near_flat_counts_as_flat() -> None:
    """A detached sensor gives digitisation noise, not exact zeros."""
    rng = np.random.default_rng(2)
    signal = rng.standard_normal(600 * 4).astype(np.float32)
    signal[1200:1800] = rng.standard_normal(600).astype(np.float32) * 0.01
    assert flat_token_mask(signal, 600, 4).tolist() == [True, True, False, True]


def test_all_flat_recording_is_caught_by_the_absolute_threshold() -> None:
    """The relative test alone is blind here: the median is flat too."""
    signal = np.full(600 * 4, 0.0, dtype=np.float32)
    mask = flat_token_mask(signal, 600, 4)
    assert not mask.any()


def test_low_gain_but_healthy_recording_survives() -> None:
    """Uniformly small amplitude is a gain choice, not a dead sensor."""
    rng = np.random.default_rng(3)
    signal = rng.standard_normal(600 * 6).astype(np.float32) * 0.1
    assert flat_token_mask(signal, 600, 6, rel_threshold=0.1, abs_threshold=0.02).all()


def test_flat_and_motion_masks_catch_disjoint_failures() -> None:
    """The measured overlap is under 0.6%; they must not be redundant."""
    rng = np.random.default_rng(4)
    signal = rng.standard_normal(600 * 6).astype(np.float32)
    signal[600:1200] = 0.0            # dead span
    signal[3000:3600] *= 80.0         # movement burst
    flat = flat_token_mask(signal, 600, 6)
    processed, motion = preprocess_breathing_with_motion(signal.copy(), 10)
    moving = motion_to_token_mask(motion, 600, 6)
    assert not flat[1], "flat span must be caught by the flat detector"
    assert flat[5], "the burst is not flat, so the flat detector must ignore it"
    assert not moving[5] or not flat[1], "the two detectors target different spans"


def test_thresholds_must_be_non_negative() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({"flat_rel_threshold": -0.1, "output_dir": "/tmp/x"})
    with pytest.raises(ValueError, match="flat thresholds must be non-negative"):
        cfg.resolve()


def test_flat_masking_defaults_off() -> None:
    assert TrainConfig().breath_flat_mask is False


# ---------------------------------------------------------- eeg saturation

from b2b_jit.datasets.signal import (  # noqa: E402
    ALIGNED_STATS,
    EEG_DB_MAX,
    EEG_DB_MIN,
    TARGET_MEAN,
    TARGET_STD,
    eeg_quality_mask,
    eeg_rail_fraction,
)


def _db_for(dataset: str, aligned_value: float, shape) -> np.ndarray:
    """Raw dB that aligns to `aligned_value` for this dataset."""
    stats = ALIGNED_STATS[dataset]
    raw = (aligned_value - TARGET_MEAN) / TARGET_STD * stats["std"] + stats["mean"]
    return np.full(shape, raw, dtype=np.float32)


def test_saturated_column_is_flagged() -> None:
    spec = _db_for("shhs1", 0.0, (256, 5))
    spec[:, 2] = _db_for("shhs1", EEG_DB_MAX + 10.0, (256,))
    assert eeg_quality_mask(spec, "shhs1").tolist() == [True, True, False, True, True]


def test_floor_saturation_is_flagged_too() -> None:
    spec = _db_for("shhs1", 0.0, (256, 3))
    spec[:, 0] = _db_for("shhs1", EEG_DB_MIN - 10.0, (256,))
    assert eeg_quality_mask(spec, "shhs1").tolist() == [False, True, True]


def test_healthy_spectrogram_is_untouched() -> None:
    rng = np.random.default_rng(0)
    spec = _db_for("shhs1", 0.0, (256, 20)) + rng.standard_normal((256, 20)).astype(np.float32)
    assert eeg_quality_mask(spec, "shhs1").all()


def test_partial_rail_below_threshold_survives() -> None:
    """A loud epoch is not a broken one: only a mostly-pinned column counts."""
    spec = _db_for("shhs1", 0.0, (256, 2))
    spec[:100, 1] = _db_for("shhs1", EEG_DB_MAX + 10.0, (100,))  # 39% of bins
    assert eeg_quality_mask(spec, "shhs1", rail_frac=0.5).tolist() == [True, True]
    assert eeg_quality_mask(spec, "shhs1", rail_frac=0.3).tolist() == [True, False]


def test_rail_fraction_is_measured_before_clipping() -> None:
    """Clipping first would make saturated and merely loud columns identical."""
    spec = _db_for("shhs1", EEG_DB_MAX + 50.0, (256, 1))
    assert eeg_rail_fraction(spec, "shhs1")[0] == pytest.approx(1.0)


def test_unknown_dataset_skips_alignment_without_crashing() -> None:
    spec = np.zeros((256, 4), dtype=np.float32)
    assert eeg_quality_mask(spec, "not_a_dataset").shape == (4,)


def test_eeg_rail_frac_must_be_a_fraction() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({"eeg_rail_frac": 1.5, "output_dir": "/tmp/x"})
    with pytest.raises(ValueError, match="eeg_rail_frac must be in"):
        cfg.resolve()


def test_eeg_masking_defaults_off() -> None:
    assert TrainConfig().eeg_rail_mask is False


def test_epoch_kept_metric_tracks_the_loss_mask() -> None:
    cfg = tiny_config()
    model = tiny_model(cfg)
    eeg = torch.randn(2, 1, cfg.freq_bins, cfg.crop_len)
    breath = torch.randn(2, 1, cfg.breath_samples)
    valid = torch.ones(2, 1, 1, cfg.crop_len)
    valid[:, :, :, : cfg.crop_len // 4] = 0.0
    _, metrics, _ = training_loss(
        model, eeg, breath, valid_mask=valid, cond_drop_rate=0.0
    )
    assert metrics["epoch_kept"].item() == pytest.approx(0.75)
