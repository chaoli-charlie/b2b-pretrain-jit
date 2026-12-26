"""Structural supervision on EEG spectrograms: LPIPS and band-power correlation.

Precedent for a perceptual term on this exact data comes from b2b-pretrain-charlie
itself: its VQGAN tokenizer trains with ``VQLPIPSWithDiscriminator`` at
``perceptual_weight: 1.0``. FRESCO applies LPIPS to the x-prediction at
``lpips_weight: 0.1``; this is the same idea with FRESCO's t-gate, minus the rest
of its perceptual stack.

Why it changes the model: MSE makes the network estimate E[x0 | x_t, breathing],
which is smooth wherever the posterior is broad -- and breathing leaves most EEG
microstructure undetermined. LPIPS penalises the missing high-frequency structure,
trading conditional-mean accuracy for sample realism. Expect l1_db to worsen while
samples sharpen; that trade is the point, so `loss_lpips` is logged separately.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def perceptual_gate(
    t: torch.Tensor,
    threshold: float,
    fully_valid: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Per-sample weights for the perceptual term, or None if nothing qualifies.

    Samples below ``threshold`` are dropped: at high noise the conditional mean
    genuinely *is* blurry, so penalising its smoothness there fights the
    diffusion objective rather than sharpening anything. Weights are renormalised
    to mean 1 over the selected samples (FRESCO's convention) so the loss
    magnitude does not depend on how many passed the gate.
    """
    mask = torch.ones_like(t) if threshold <= 0 else (t >= threshold).to(t.dtype)
    if fully_valid is not None:
        # Zero-padded windows would be scored against a constant -1 region that
        # the MSE path masks out; exclude them instead of penalising it.
        mask = mask * fully_valid.to(t.dtype)
    selected = mask.sum()
    if selected <= 0:
        return None
    return mask * (mask.numel() / selected)


# Training-time band edges in Hz. Mirrors online_eval.BANDS; a test asserts the
# two stay identical so the loss and the metric cannot drift apart.
TRAIN_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 32.0),
}
TRAIN_SPECTROGRAM_FMAX = 32.0


def _pearson_per_sample(
    a: torch.Tensor, b: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Differentiable masked Pearson correlation over the last axis, per sample."""
    count = weights.sum(dim=-1).clamp_min(1.0)
    a_centered = (a - (a * weights).sum(dim=-1, keepdim=True) / count[:, None]) * weights
    b_centered = (b - (b * weights).sum(dim=-1, keepdim=True) / count[:, None]) * weights
    numerator = (a_centered * b_centered).sum(dim=-1)
    # Clamp INSIDE the sqrt, not after it. d/dx sqrt(x) is infinite at 0, so a
    # zero-variance prediction -- which is exactly what final_layer_zero gives on
    # step 0 -- produces NaN gradients even though the forward value is finite.
    eps = 1e-12
    denominator = (
        a_centered.pow(2).sum(dim=-1).clamp_min(eps).sqrt()
        * b_centered.pow(2).sum(dim=-1).clamp_min(eps).sqrt()
    )
    return numerator / denominator


# Slope kept outside [-1, 1] by _soft_limit. A hard clamp is the natural way to
# stop the 10 ** (2.5x + 0.5) exponential from overflowing on an unconstrained
# pred_x0, but it zeroes the gradient exactly where the penalty is largest: the
# sharp-patch256 run logged scale penalties up to 8.5e4 at grad_norm 0.07,
# because every sample responsible had saturated the clamp and passed nothing
# back. A leaky limiter keeps the in-range values bit-identical and leaves a
# small, finite gradient on the samples that are out of range.
_SOFT_LIMIT_SLOPE = 0.1


def _soft_limit(
    x: torch.Tensor, lo: float = -1.0, hi: float = 1.0, slope: float = _SOFT_LIMIT_SLOPE
) -> torch.Tensor:
    """Identity on ``[lo, hi]``, linear with reduced slope outside it."""
    hard = x.clamp(lo, hi)
    return hard + slope * (x - hard)


def _band_series(
    x: torch.Tensor, lo: int, hi: int, domain: str
) -> torch.Tensor:
    """Per-epoch band power as a ``[B, T]`` series.

    ``log``        mean dB across the band's bins. Well conditioned, but nearly
                   blind to temporal smoothing: a 32-minute moving average still
                   scores 0.67 here.
    ``linear_norm`` the band's share of total linear power, which is what b2b's
                   reported metric correlates. Smoothing costs ~0.15 more here, so
                   it is the domain that actually penalises the blur. Normalised by
                   total power (rather than raw 10 ** (2.5x + 0.5)) to stay bounded
                   in (0, 1); the input is limited first because pred_x0 is
                   unconstrained and the exponential would otherwise overflow.
    """
    if domain == "log":
        return x[:, 0, lo:hi].mean(dim=1)
    if domain == "linear_norm":
        # The leaky region is unbounded, so a hard backstop still has to exist or
        # 10 ** (2.5x + 0.5) overflows float32 around |pred| = 130. At +-8 the
        # exponent reaches 1e20, far outside anything a converging model emits,
        # so this caps only genuinely pathological predictions -- and unlike the
        # +-1 clamp it replaced, it does not sit where ordinary training lands.
        limited = _soft_limit(x[:, 0].float()).clamp(-8.0, 8.0)
        power = torch.pow(10.0, limited * 2.5 + 0.5)
        band = power[:, lo:hi].sum(dim=1)
        total = power.sum(dim=1)
        return band / total.clamp_min(1e-12)
    raise ValueError(f"unknown corr domain {domain!r}; use 'log' or 'linear_norm'")


def temporal_difference_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    domain: str = "log",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalise over-smoothing via the epoch-to-epoch change in band power.

    Every other loss here looks at levels only, and levels are a poor detector of
    blur: a 4-minute moving average still correlates 0.83 on levels while
    correlating 0.065 on first differences, with 6x too little variation. Two
    complementary terms, because either alone is gameable:

    ``corr``  1 - Pearson between predicted and true first differences: punishes
              getting the TIMING of changes wrong.
    ``scale`` Huber(log std(pred diffs) - log std(true diffs)): punishes the
              missing MAGNITUDE of variation. On its own it is satisfied by
              injecting plausible-but-wrong jitter, which the corr term rejects.

    The scale term was ``(std_pred / std_true - 1) ** 2`` in the sharp-patch256
    run and that is why the run failed. A squared bare ratio is unbounded above
    and ``var_true`` is only floored at 1e-12, so one degenerate window outvoted
    the batch: the term reached 8.5e4, and on 79 of 544 logged steps the
    0.01-weighted contribution exceeded the diffusion loss by two orders of
    magnitude. In log space it is symmetric (2x too smooth costs what 2x too
    variable costs, which the squared ratio got badly wrong) and Huber caps the
    GRADIENT at 1 while letting the value grow only linearly, so a degenerate
    window is bounded rather than fatal.

    Both terms are O(1) so the single weight does not need per-term tuning.
    """
    freq_bins = pred.shape[-2]
    scale_hz = freq_bins / TRAIN_SPECTROGRAM_FMAX
    if valid_mask is None:
        mask = torch.ones(
            pred.shape[0], pred.shape[-1], device=pred.device, dtype=pred.dtype
        )
    else:
        mask = valid_mask.reshape(valid_mask.shape[0], -1).to(dtype=pred.dtype)
    # a difference is valid only where both of its endpoints are
    pair_mask = mask[:, 1:] * mask[:, :-1]
    corr_total = pred.new_zeros(())
    scale_total = pred.new_zeros(())
    log_ratio_total = pred.new_zeros(())
    eps = 1e-12
    for name, (low, high) in TRAIN_BANDS.items():
        lo = int(round(low * scale_hz))
        hi = max(int(round(high * scale_hz)), lo + 1)
        d_pred = _band_series(pred, lo, hi, domain).diff(dim=-1)
        d_true = _band_series(target, lo, hi, domain).diff(dim=-1)
        correlation = _pearson_per_sample(d_pred, d_true, pair_mask)
        # log std ratio of the differences, masked; the log keeps it symmetric
        # and Huber keeps its gradient bounded
        count = pair_mask.sum(dim=-1).clamp_min(1.0)
        var_pred = (d_pred.pow(2) * pair_mask).sum(dim=-1) / count
        var_true = (d_true.pow(2) * pair_mask).sum(dim=-1) / count
        log_ratio = 0.5 * (var_pred.clamp_min(eps).log() - var_true.clamp_min(eps).log())
        scale_term = F.huber_loss(
            log_ratio, torch.zeros_like(log_ratio), reduction="none", delta=1.0
        )
        if weights is not None:
            w = weights.to(correlation.dtype)
            correlation = correlation * w
            scale_term = scale_term * w
            log_ratio = log_ratio * w
        corr_total = corr_total + correlation.mean()
        scale_total = scale_total + scale_term.mean()
        log_ratio_total = log_ratio_total + log_ratio.mean()
    n = len(TRAIN_BANDS)
    corr_part = 1.0 - corr_total / n
    scale_part = scale_total / n
    parts = {
        "tdiff_corr": (corr_total / n).detach(),
        "tdiff_scale_penalty": scale_part.detach(),
        # Signed, so the logs say WHICH WAY the variation is wrong: 0 is right,
        # negative is over-smoothed (the failure this term exists to catch),
        # positive is over-jittered. The unsigned penalty alone cannot tell
        # those apart, which is how sharp-patch256 converged to a std ratio of
        # ~2.7 without it being visible in the loss curve.
        "tdiff_log_ratio": (log_ratio_total / n).detach(),
    }
    return 0.5 * corr_part + 0.5 * scale_part, parts


# ECG scalogram rows are log-spaced over 0.5-40 Hz (256 rows).
ECG_BANDS: dict[str, tuple[float, float]] = {
    "hr": (0.7, 2.5),     # heart-rate fundamental
    "harm": (2.5, 8.0),   # its harmonics / P-T waves
    "qrs": (8.0, 40.0),   # QRS energy
}


# HRV spectrogram rows are log-spaced over 0.01-0.5 Hz (b2b_jit/hrv.py).
HRV_BANDS: dict[str, tuple[float, float]] = {
    "vlf": (0.01, 0.04),  # apnea / periodic-breathing heart-rate cycling
    "lf": (0.04, 0.15),   # baroreflex, sympathetic; arousal surges
    "hf": (0.15, 0.5),    # respiratory sinus arrhythmia (vagal)
}
ECG_AXIS = {"scalogram": (0.5, 40.0), "hrv": (0.01, 0.5)}


def ecg_bands(kind: str = "scalogram") -> dict[str, tuple[float, float]]:
    return HRV_BANDS if kind == "hrv" else ECG_BANDS


def ecg_band_rows(band: tuple[float, float], freq_bins: int = 256, kind: str = "scalogram") -> slice:
    lo, hi = band
    fmin, fmax = ECG_AXIS[kind]
    f = fmin * (fmax / fmin) ** (torch.arange(freq_bins, dtype=torch.float64) / (freq_bins - 1))
    idx = torch.nonzero((f >= lo) & (f <= hi)).flatten()
    return slice(int(idx[0]), int(idx[-1]) + 1)


def ecg_band_series(x: torch.Tensor, band: tuple[float, float], kind: str = "scalogram") -> torch.Tensor:
    """``[B, 1, F, T]`` ECG image -> ``[B, T]`` mean band power over time."""
    rows = ecg_band_rows(band, x.shape[-2], kind)
    return x[:, 0, rows].float().mean(dim=1)


def ecg_band_correlation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    weights: torch.Tensor,
    kind: str = "scalogram",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """1 - mean over ECG bands of the Pearson correlation OVER TIME.

    Level- and gain-invariant, so it rewards only following the night's
    changes (heart-rate dynamics), which pixel losses barely do. ``weights``
    selects windows (ECG target, enough supervised epochs).
    """
    mask = valid_mask.reshape(valid_mask.shape[0], -1).to(dtype=torch.float32)
    total = pred.new_zeros((), dtype=torch.float32)
    per_band: dict[str, torch.Tensor] = {}
    bands = ecg_bands(kind)
    for name, band in bands.items():
        corr = _pearson_per_sample(
            ecg_band_series(pred, band, kind), ecg_band_series(target, band, kind), mask
        )
        value = (corr * weights.to(corr.dtype)).mean()
        per_band[name] = value.detach()
        total = total + value
    return 1.0 - total / len(bands), per_band


def band_power_correlation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    domain: str = "log",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """1 - mean band-power correlation, computed on the x-prediction directly.

    This is only possible because the model predicts the spectrogram itself: in a
    token model the output is codebook logits, and reaching band power would mean
    decoding through the tokenizer.

    Deliberately computed on mean dB (log domain), not on the linear power that
    online_eval's b2b-comparable metric uses. Linear power spans orders of
    magnitude, so as a *loss* it would let a handful of high-power epochs dominate
    the gradient; the exponential also makes it prone to blowing up. The linear
    definition stays for evaluation only.

    Pearson correlation is invariant to scale and shift, so this term supplies no
    gradient on absolute level -- it is a complement to the velocity MSE (which
    fixes level), not a replacement.
    """
    freq_bins = pred.shape[-2]
    scale = freq_bins / TRAIN_SPECTROGRAM_FMAX
    if valid_mask is None:
        mask = torch.ones(
            pred.shape[0], pred.shape[-1], device=pred.device, dtype=pred.dtype
        )
    else:
        mask = valid_mask.reshape(valid_mask.shape[0], -1).to(dtype=pred.dtype)
    per_band: dict[str, torch.Tensor] = {}
    total = pred.new_zeros(())
    for name, (low, high) in TRAIN_BANDS.items():
        lo = int(round(low * scale))
        hi = max(int(round(high * scale)), lo + 1)
        pred_band = _band_series(pred, lo, hi, domain)
        target_band = _band_series(target, lo, hi, domain)
        correlation = _pearson_per_sample(pred_band, target_band, mask)
        if weights is not None:
            correlation = correlation * weights.to(correlation.dtype)
        value = correlation.mean()
        per_band[name] = value.detach()
        total = total + value
    mean_correlation = total / len(TRAIN_BANDS)
    return 1.0 - mean_correlation, per_band


class SpectrogramLPIPS(nn.Module):
    """LPIPS on a [-1, 1] spectrogram, as a whole image or band-balanced.

    ``mode="image"``: the whole image, resized to ``resolution`` squared.
    ``mode="bands"`` (EEG only): each TRAIN_BANDS band's rows are cropped,
    resampled to ``band_height`` rows at FULL time resolution, scored
    separately, and combined with ``band_weights`` (equal when empty). On the
    linear 0-32 Hz axis beta is half the image, so whole-image LPIPS weights it
    by area, while per pixel it is ~2.4x LESS sensitive there than in
    alpha/sigma (scripts/data_audit/lpips_band_sensitivity.py). Equal-height
    crops remove the area weighting; band_weights can remove the per-pixel one.
    Callers pass ``use_bands=False`` for non-EEG images (the HRV channel).
    """

    def __init__(
        self,
        net: str = "vgg",
        resolution: int = 256,
        mode: str = "image",
        band_height: int = 64,
        band_weights: tuple[float, ...] | list[float] = (),
        freq_bins: int = 256,
    ):
        super().__init__()
        import lpips

        self.model = lpips.LPIPS(net=net, verbose=False)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.resolution = int(resolution)
        if mode not in ("image", "bands"):
            raise ValueError(f"unknown LPIPS mode {mode!r}")
        self.mode = mode
        self.band_height = int(band_height)
        scale = freq_bins / TRAIN_SPECTROGRAM_FMAX
        self.band_names = list(TRAIN_BANDS)
        self.band_rows = [
            slice(int(round(lo * scale)), max(int(round(hi * scale)), int(round(lo * scale)) + 1))
            for lo, hi in TRAIN_BANDS.values()
        ]
        w = list(band_weights) if band_weights else [1.0] * len(self.band_rows)
        if len(w) != len(self.band_rows) or min(w) < 0 or sum(w) <= 0:
            raise ValueError(f"band_weights needs {len(self.band_rows)} non-negative values, got {w}")
        self.register_buffer("band_w", torch.tensor(w, dtype=torch.float32) / sum(w), persistent=False)

    def _prepare_band(self, x: torch.Tensor, rows: slice) -> torch.Tensor:
        x = x[:, :, rows].clamp(-1.0, 1.0)
        if x.shape[-2] != self.band_height:
            x = F.interpolate(x, size=(self.band_height, x.shape[-1]), mode="bilinear",
                              align_corners=False, antialias=x.shape[-2] > self.band_height)
        return x.expand(-1, 3, -1, -1)

    def band_distances(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """``[B, n_bands]`` per-band LPIPS."""
        return torch.stack(
            [self.model(self._prepare_band(pred, r), self._prepare_band(target, r)).view(-1)
             for r in self.band_rows], dim=1)

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, 1, F, T]`` in [-1, 1] to the 3-channel square LPIPS expects."""
        x = x.clamp(-1.0, 1.0)
        if self.resolution > 0 and x.shape[-2:] != (self.resolution, self.resolution):
            x = F.interpolate(
                x,
                size=(self.resolution, self.resolution),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return x.expand(-1, 3, -1, -1)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor | None = None,
        use_bands: bool = True,
    ) -> torch.Tensor:
        if self.mode == "bands" and use_bands:
            distance = (self.band_distances(pred, target) * self.band_w.to(pred.dtype)).sum(dim=1)
        else:
            distance = self.model(self._prepare(pred), self._prepare(target)).view(-1)
        if weights is None:
            return distance.mean()
        return (distance * weights.to(distance.dtype)).mean()
