"""x-prediction flow-matching objective, transplanted from ``fresco/diffusion.py``.

The interpolation, the log-normal timestep distribution, the scaled noise and the
velocity-space MSE are identical; only the conditioning differs (breathing
signal instead of text embeddings) and the loss can ignore zero-padded epochs.
"""

from __future__ import annotations

import torch
from torch import nn

from .perceptual import (
    band_power_correlation_loss,
    ecg_band_correlation_loss,
    perceptual_gate,
    temporal_difference_loss,
)


def sample_lognorm(
    batch: int, mu: float, sigma: float, device: torch.device
) -> torch.Tensor:
    z = torch.randn(batch, device=device) * sigma + mu
    return torch.sigmoid(z).clamp(1e-5, 1.0 - 1e-5)


def training_loss(
    model: nn.Module,
    eeg: torch.Tensor,
    breath: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    breath_mask: torch.Tensor | None = None,
    cond_drop_rate: float = 0.1,
    t_lognorm_mu: float = -0.8,
    t_lognorm_sigma: float = 0.8,
    noise_scale: float = 2.0,
    perceptual: nn.Module | None = None,
    perceptual_weight: float = 0.0,
    percept_t_threshold: float = 0.0,
    corr_weight: float = 0.0,
    corr_t_threshold: float = 0.0,
    corr_domain: str = "log",
    tdiff_weight: float = 0.0,
    tdiff_t_threshold: float = 0.1,
    tdiff_domain: str = "log",
    ecg_weight: float = 1.0,
    ecg_perceptual_weight: float | None = None,
    exclusive_modality: bool = False,
    ecg_target_prob: float = 0.5,
    ecg_corr_weight: float = 0.0,
    ecg_corr_t_threshold: float = 0.0,
    ecg_corr_min_epochs: int = 32,
    ecg_kind: str = "scalogram",
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """One denoising step on a batch of EEG spectrograms.

    Args:
        eeg: clean spectrogram ``[B, C, F, T]`` in [-1, 1]: channel 0 is EEG,
            channel 1 (when present) the ECG scalogram.
        breath: breathing signal ``[B, 1, T * 300]``.
        valid_mask: optional ``[B, 1, 1, T]`` or per-channel ``[B, C, 1, T]``
            float mask that is 1 on supervised epochs and 0 elsewhere.
        cond_drop_rate: probability of dropping the breathing condition, which
            trains the null-token branch used by classifier-free guidance.
        ecg_weight: weight of channel 1 relative to channel 0 in the MSE.
        ecg_perceptual_weight: LPIPS weight on the ECG channel; None uses
            ``perceptual_weight``, 0 turns ECG LPIPS off.
        exclusive_modality: with two channels, train ONE target channel per
            window: the other channel's input is replaced by pure noise and it
            carries no loss, so EEG and ECG can only be predicted from the
            breathing, never from each other.
        ecg_target_prob: probability that ECG is the target, for windows that
            have both (a window without ECG always targets EEG, and one without
            EEG always targets ECG).

    Returns:
        ``(loss, metrics, pred_x0)``.
    """
    b = eeg.shape[0]
    device = eeg.device
    # `cond_mask` is always a tensor, never None, so torch.where in the model
    # always runs and null_breath_token always receives a gradient -- otherwise
    # a batch with nothing masked would leave it unused and break DDP's
    # static_graph assumption.
    cond_mask = torch.ones(b, device=device, dtype=torch.bool)
    if cond_drop_rate > 0:
        cond_mask = ~(torch.rand(b, device=device) < cond_drop_rate)
    if breath_mask is not None:
        # [B] condition dropout AND [B, tokens] artefact mask: a token is used
        # only if the sample was kept and that token carries usable breathing.
        cond_mask = cond_mask[:, None] & breath_mask.to(device=device, dtype=torch.bool)
    t = sample_lognorm(b, t_lognorm_mu, t_lognorm_sigma, device)
    t_view = t[:, None, None, None]
    noise = torch.randn_like(eeg) * noise_scale
    x_t = eeg * t_view + noise * (1.0 - t_view)
    channels = eeg.shape[1]
    if channels > 1 and valid_mask is None:
        valid_mask = torch.ones_like(eeg[:, :, :1])
    # What each window has, before any target selection: the coverage metrics
    # (epoch_kept, window_kept, ecg_epoch_kept) keep meaning "supervisable".
    coverage = valid_mask
    ecg_target = None
    if exclusive_modality and channels > 1:
        has = valid_mask.reshape(b, channels, -1).sum(dim=-1) > 0  # [B, C]
        draw = torch.rand(b, device=device) < ecg_target_prob
        ecg_target = has[:, 1] & (draw | ~has[:, 0])
        selector = torch.stack([~ecg_target, ecg_target], dim=1)[:, :, None, None]
        # Hidden channel: pure noise in the input (no information about it),
        # and no loss on its output.
        x_t = torch.where(selector, x_t, noise)
        valid_mask = valid_mask * selector.to(valid_mask.dtype)
    pred_x0 = model(x_t, t, breath, cond_mask)
    denominator = (1.0 - t_view).clamp_min(0.05)
    target = (eeg - x_t) / denominator
    v_pred = (pred_x0 - x_t) / denominator
    squared = (v_pred - target).pow(2)
    # The EEG-only view of the mask, for the auxiliary terms and EEG metrics.
    eeg_valid = valid_mask[:, :1] if valid_mask is not None else None
    if valid_mask is None:
        per_sample = squared.mean(dim=(1, 2, 3))
    else:
        weights = valid_mask.to(dtype=squared.dtype).expand_as(squared)
        if channels > 1:
            scale = torch.ones(channels, device=device, dtype=weights.dtype)
            scale[1] = ecg_weight
            weights = weights * scale[None, :, None, None]
        per_sample = (squared * weights).sum(dim=(1, 2, 3)) / weights.sum(
            dim=(1, 2, 3)
        ).clamp_min(1e-6)
        if ecg_target is not None:
            # One channel per window, so the per-pixel channel weight above
            # cancels; apply ecg_weight per window instead.
            per_sample = per_sample * torch.where(
                ecg_target, torch.full_like(per_sample, ecg_weight), torch.ones_like(per_sample)
            )
    if valid_mask is None:
        loss = per_sample.mean()
    else:
        # A sample whose valid_mask is entirely zero was dropped upstream (a
        # short recording, or a window whose breathing is mostly artefact).
        # Averaging it in as a zero would dilute the loss; exclude it instead.
        kept = (weights.sum(dim=(1, 2, 3)) > 0).to(dtype=per_sample.dtype)
        loss = (per_sample * kept).sum() / kept.sum().clamp_min(1.0)
    diffusion_loss = loss.detach()
    # Band correlation / temporal difference are defined on EEG bands, so they
    # see channel 0 only. LPIPS is applied to each channel separately.
    pred_eeg, true_eeg = pred_x0[:, :1], eeg[:, :1]
    lpips_value = None
    if perceptual is not None and perceptual_weight > 0:
        fully_valid = None
        if eeg_valid is not None:
            # a window is fully valid when no time column is masked out
            fully_valid = eeg_valid.reshape(eeg_valid.shape[0], -1).min(dim=-1).values
        gate = perceptual_gate(t, percept_t_threshold, fully_valid)
        if gate is not None:
            lpips_value = perceptual(pred_eeg, true_eeg, gate)
            loss = loss + perceptual_weight * lpips_value
    # ECG LPIPS: same network and noise-level gate, restricted to windows whose
    # ECG has no masked epoch (missing file, uncovered crop, flat lead, padding).
    lpips_ecg_value = None
    ecg_lpips_weight = perceptual_weight if ecg_perceptual_weight is None else ecg_perceptual_weight
    if perceptual is not None and ecg_lpips_weight > 0 and channels > 1:
        ecg_valid = valid_mask[:, 1:2]
        fully_valid_ecg = ecg_valid.reshape(ecg_valid.shape[0], -1).min(dim=-1).values
        gate_ecg = perceptual_gate(t, percept_t_threshold, fully_valid_ecg)
        if gate_ecg is not None:
            # EEG band edges mean nothing on the ECG/HRV image: whole-image LPIPS
            lpips_ecg_value = perceptual(pred_x0[:, 1:2], eeg[:, 1:2], gate_ecg, use_bands=False)
            loss = loss + ecg_lpips_weight * lpips_ecg_value
    # ECG over-time band correlation: windows whose ECG is supervised (the
    # target, in exclusive mode) on at least ecg_corr_min_epochs epochs.
    ecg_corr_value = None
    ecg_corr_bands: dict[str, torch.Tensor] = {}
    if ecg_corr_weight > 0 and channels > 1:
        ecg_valid_corr = valid_mask[:, 1:2]
        enough = (ecg_valid_corr.reshape(b, -1).sum(dim=-1) >= ecg_corr_min_epochs).to(t.dtype)
        gate_ecg_corr = perceptual_gate(t, ecg_corr_t_threshold, enough)
        if gate_ecg_corr is not None:
            ecg_corr_value, ecg_corr_bands = ecg_band_correlation_loss(
                pred_x0[:, 1:2], eeg[:, 1:2], ecg_valid_corr, gate_ecg_corr, kind=ecg_kind
            )
            loss = loss + ecg_corr_weight * ecg_corr_value
    corr_value = None
    corr_bands: dict[str, torch.Tensor] = {}
    if corr_weight > 0:
        fully_valid_corr = None
        if eeg_valid is not None:
            fully_valid_corr = eeg_valid.reshape(eeg_valid.shape[0], -1).min(dim=-1).values
        gate_corr = perceptual_gate(t, corr_t_threshold, fully_valid_corr)
        if gate_corr is not None:
            corr_value, corr_bands = band_power_correlation_loss(
                pred_eeg, true_eeg, valid_mask=eeg_valid, weights=gate_corr,
                domain=corr_domain,
            )
            loss = loss + corr_weight * corr_value
    tdiff_value = None
    tdiff_parts: dict[str, torch.Tensor] = {}
    if tdiff_weight > 0:
        fully_valid_td = None
        if eeg_valid is not None:
            fully_valid_td = eeg_valid.reshape(eeg_valid.shape[0], -1).min(dim=-1).values
        # Gated on its own threshold, not corr's: below it the change timing is
        # unknowable and only the magnitude half is reachable, which is an
        # instruction to emit jitter.
        gate_td = perceptual_gate(t, tdiff_t_threshold, fully_valid_td)
        if gate_td is not None:
            tdiff_value, tdiff_parts = temporal_difference_loss(
                pred_eeg, true_eeg, valid_mask=eeg_valid, weights=gate_td,
                domain=tdiff_domain,
            )
            loss = loss + tdiff_weight * tdiff_value
    with torch.no_grad():
        # x0_l1 / epoch_kept / window_kept stay EEG-only so their history is
        # continuous with the single-channel runs; ECG gets its own keys.
        error = (pred_eeg - true_eeg).abs()
        if eeg_valid is None:
            x0_l1 = error.mean()
        else:
            eeg_weights = eeg_valid.to(dtype=error.dtype).expand_as(error)
            x0_l1 = (error * eeg_weights).sum() / eeg_weights.sum().clamp_min(1.0)
        ecg_metrics: dict[str, torch.Tensor] = {}
        if channels > 1:
            # valid_mask is always set here (filled with ones above)
            ecg_valid = valid_mask[:, 1:2].to(dtype=error.dtype)
            ecg_weights = ecg_valid.expand_as(error)
            ecg_count = ecg_weights.sum().clamp_min(1.0)
            ecg_metrics = {
                "loss_eeg": (squared[:, :1] * eeg_weights).sum()
                / eeg_weights.sum().clamp_min(1.0),
                "loss_ecg": (squared[:, 1:2] * ecg_weights).sum() / ecg_count,
                "x0_l1_ecg": ((pred_x0[:, 1:2] - eeg[:, 1:2]).abs() * ecg_weights).sum()
                / ecg_count,
                "ecg_epoch_kept": coverage[:, 1:2].to(dtype=error.dtype).mean(),
            }
    metrics = {
        "loss": loss.detach(),
        "loss_diffusion": diffusion_loss,
        "x0_l1": x0_l1,
        "t_mean": t.mean().detach(),
        "cond_kept": cond_mask.float().mean().detach(),
        # Fraction of samples whose window survived artefact filtering. With
        # breath_artifact_mask off this is always 1.
        # Mean fraction of epochs surviving the loss mask -- padding, dropped
        # windows and saturated EEG columns together.
        "epoch_kept": (
            coverage[:, :1].mean().detach()
            if coverage is not None
            else torch.ones((), device=device)
        ),
        "window_kept": (
            (coverage[:, :1].reshape(coverage.shape[0], -1).sum(dim=-1) > 0)
            .float()
            .mean()
            .detach()
            if coverage is not None
            else torch.ones((), device=device)
        ),
        **ecg_metrics,
    }
    if ecg_target is not None:
        metrics["ecg_target_frac"] = ecg_target.float().mean().detach()
    if lpips_value is not None:
        metrics["loss_lpips"] = lpips_value.detach()
        metrics["loss_lpips_weighted"] = (perceptual_weight * lpips_value).detach()
    if ecg_corr_value is not None:
        metrics["loss_ecg_corr"] = ecg_corr_value.detach()
        metrics["loss_ecg_corr_weighted"] = (ecg_corr_weight * ecg_corr_value).detach()
        for name, value in ecg_corr_bands.items():
            metrics[f"train_ecg_corr_{name}"] = value
    if lpips_ecg_value is not None:
        metrics["loss_lpips_ecg"] = lpips_ecg_value.detach()
        metrics["loss_lpips_ecg_weighted"] = (ecg_lpips_weight * lpips_ecg_value).detach()
    if tdiff_value is not None:
        metrics["loss_tdiff"] = tdiff_value.detach()
        metrics["loss_tdiff_weighted"] = (tdiff_weight * tdiff_value).detach()
        metrics.update(tdiff_parts)
    if corr_value is not None:
        metrics["loss_corr"] = corr_value.detach()
        metrics["loss_corr_weighted"] = (corr_weight * corr_value).detach()
        # the correlation itself, per band, is easier to read than 1 - corr
        for name, value in corr_bands.items():
            metrics[f"train_corr_{name}"] = value
    return loss, metrics, pred_x0
