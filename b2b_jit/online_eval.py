"""Sample previews and validation metrics.

FRESCO measures FID against MS-COCO; a breathing-to-EEG model is a paired
translation task, so the online evaluation instead compares each generated
spectrogram with the ground-truth spectrogram for the same window: absolute
error in dB and the correlation of per-band power over time, which is the
clinically meaningful axis (sleep-stage structure).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .config import TrainConfig
from .data import spectrogram_target
from .datasets.signal import (
    ECG_DB_MAX,
    ECG_DB_MIN,
    EEG_DB_MAX,
    EEG_DB_MIN,
    HRV_DB_HALF_RANGE,
    denormalize_ecg_scalogram,
    denormalize_eeg_spectrogram,
    denormalize_hrv_spectrogram,
)
from .sampling import euler_sample
from .perceptual import ECG_AXIS, ecg_band_series, ecg_bands
from .utils import amp_dtype, is_main, unwrap

# Frequency bands in Hz; the 256 spectrogram bins span 0-32 Hz.
BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 32.0),
}
SPECTROGRAM_FMAX = 32.0
# ECG scalogram bins are log-spaced over this range (the files' `freqs`).

# b2b-pretrain-charlie's band edges (taming/modules/losses/eeg_metrics.py uses
# 8 * [0,4], 8 * [4,8], ...). Only delta differs from BANDS above: b2b includes
# 0-0.5 Hz, where power is highest, so its delta L1 is not interchangeable with a
# 0.5 Hz cut. Kept separate so our own metric history stays continuous while the
# l1_* family below is directly comparable to b2b's numbers.
B2B_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 32.0),
}


def sample_preview_due(cfg: TrainConfig, step: int) -> bool:
    return cfg.sample_every > 0 and step > 0 and step % cfg.sample_every == 0


def validation_due(cfg: TrainConfig, step: int) -> bool:
    return cfg.eval_every > 0 and step > 0 and step % cfg.eval_every == 0


def band_slice(name: str, freq_bins: int) -> slice:
    low, high = BANDS[name]
    scale = freq_bins / SPECTROGRAM_FMAX
    return slice(int(round(low * scale)), max(int(round(high * scale)), 1))


def b2b_band_slice(name: str, freq_bins: int) -> slice:
    low, high = B2B_BANDS[name]
    scale = freq_bins / SPECTROGRAM_FMAX
    return slice(int(round(low * scale)), max(int(round(high * scale)), 1))


def _capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def _restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def fixed_noise(
    cfg: TrainConfig,
    batch_size: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    samples = []
    for index in range(batch_size):
        generator = torch.Generator(device=device).manual_seed(seed + index)
        samples.append(
            torch.randn(
                cfg.spec_channels,
                cfg.freq_bins,
                cfg.crop_len,
                generator=generator,
                device=device,
                dtype=dtype,
            )
            * cfg.noise_scale
        )
    return torch.stack(samples)


# Compiled wrappers for sampling, keyed by the module they wrap. The EMA model is
# a plain deepcopy that train.py never compiles, so without this every evaluation
# ran it eagerly and gave up the 2.5x compile speedup. Cached because compiling
# on each call would pay the ~60 s warmup every eval.
_SAMPLING_COMPILED: dict[int, torch.nn.Module] = {}


def sampling_module(model: torch.nn.Module, compile_model: bool) -> torch.nn.Module:
    """The module to sample with: DDP stripped, but the compiled graph KEPT.

    ``unwrap`` also strips ``_orig_mod``, which is right for checkpointing and
    wrong here -- it hands back the eager module and discards compilation.
    """
    source = model.module if hasattr(model, "module") else model
    if not compile_model or hasattr(source, "_orig_mod"):
        return source
    key = id(source)
    compiled = _SAMPLING_COMPILED.get(key)
    if compiled is None:
        compiled = torch.compile(source)
        _SAMPLING_COMPILED[key] = compiled
    return compiled


@torch.no_grad()
def generate(
    cfg: TrainConfig,
    model: torch.nn.Module,
    breath: torch.Tensor,
    steps: int,
    guidance_scale: float,
    initial_noise: torch.Tensor | None,
    breath_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    source = sampling_module(model, cfg.compile_model)
    eager = unwrap(model)
    was_training = eager.training
    eager.eval()
    solve = lambda hold: euler_sample(
        source,
        breath,
        cfg.freq_bins,
        cfg.crop_len,
        steps=steps,
        guidance_scale=guidance_scale,
        noise_scale=cfg.noise_scale,
        initial_noise=initial_noise,
        breath_mask=breath_mask,
        autocast_dtype=amp_dtype(cfg.amp_dtype),
        channels=cfg.spec_channels,
        hold_channels=hold,
    )
    try:
        if cfg.exclusive_modality_training and cfg.spec_channels > 1:
            # Trained one target per window with the other at pure noise, so
            # generate each modality separately under exactly that condition.
            eeg = solve((1,))[:, :1]
            ecg = solve((0,))[:, 1:2]
            return torch.cat([eeg, ecg], dim=1)
        return solve(())
    finally:
        eager.train(was_training)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.expand_as(values)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _masked_pearson_per_sample(
    a: torch.Tensor, b: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Masked Pearson over the last axis, one value per sample."""
    count = weights.sum(dim=-1).clamp_min(1.0)
    a_mean = (a * weights).sum(dim=-1) / count
    b_mean = (b * weights).sum(dim=-1) / count
    a_c = (a - a_mean[:, None]) * weights
    b_c = (b - b_mean[:, None]) * weights
    denominator = a_c.pow(2).sum(dim=-1).sqrt() * b_c.pow(2).sum(dim=-1).sqrt()
    return (a_c * b_c).sum(dim=-1) / denominator.clamp_min(1e-12)


def _masked_pearson(a: torch.Tensor, b: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Per-sample Pearson over time, averaged over finite samples.

    Mirrors b2b's loop over np.corrcoef per recording with non-finite values
    skipped, but restricted to valid (non-padded) epochs.
    """
    per_sample = _masked_pearson_per_sample(a, b, weights)
    finite = torch.isfinite(per_sample)
    if not bool(finite.any()):
        return torch.zeros((), device=a.device, dtype=a.dtype)
    return per_sample[finite].mean()


def b2b_bandpower_corr(
    generated: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    band: str,
    normalized: bool = False,
) -> torch.Tensor:
    """b2b's ``bandpower_corr``, computed exactly as it does.

    The difference from :func:`_band_correlation` matters: b2b converts the
    normalised spectrogram back to LINEAR power (10 ** (x * 2.5 + 0.5), which is
    10 ** (dB / 10) for our normalisation) and sums over the band's bins, then
    correlates that over time. Linear power is heavy-tailed, so its correlation is
    driven by high-power epochs, whereas correlating mean dB weights epochs
    evenly. The two are not interchangeable, and only this one is comparable to
    b2b's logged test_fold_metrics/bandpower_corr_*.
    """
    bins = b2b_band_slice(band, generated.shape[-2])
    gen_power = torch.pow(10.0, generated[:, 0, bins].float() * 2.5 + 0.5).sum(dim=-2)
    ref_power = torch.pow(10.0, target[:, 0, bins].float() * 2.5 + 0.5).sum(dim=-2)
    if normalized:
        gen_total = torch.pow(10.0, generated[:, 0].float() * 2.5 + 0.5).sum(dim=-2)
        ref_total = torch.pow(10.0, target[:, 0].float() * 2.5 + 0.5).sum(dim=-2)
        gen_power = gen_power / gen_total.clamp_min(1e-12)
        ref_power = ref_power / ref_total.clamp_min(1e-12)
    return _masked_pearson(gen_power, ref_power, mask[:, 0, 0].float())


def b2b_pixel_corr(
    generated: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, band: str | None = None
) -> torch.Tensor:
    """b2b's ``get_corr`` family: Pearson over flattened (frequency, time) pixels."""
    if band is None:
        gen, ref = generated[:, 0].float(), target[:, 0].float()
    else:
        bins = b2b_band_slice(band, generated.shape[-2])
        gen, ref = generated[:, 0, bins].float(), target[:, 0, bins].float()
    weights = mask[:, 0, 0].float()[:, None, :].expand_as(gen)
    return _masked_pearson(
        gen.reshape(gen.shape[0], -1), ref.reshape(ref.shape[0], -1),
        weights.reshape(weights.shape[0], -1),
    )


def _ecg_metric_sums(
    generated: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, kind: str = "scalogram"
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """ECG metrics as ``name -> (sum, count)`` over supervised pixels / samples.

    Returned as sums rather than per-batch means because ECG coverage is
    uneven: a batch of bwh or sleepfm windows has no ECG at all, and averaging
    its 0 in per batch would drag every ECG metric toward zero.
    """
    weights = mask.expand_as(generated).float()
    error = (generated - target).abs().float()
    pixels = weights.sum()
    # per-sample pixel correlation (b2b_pixel_corr's definition), restricted
    # to samples that have any ECG
    has_ecg = mask[:, 0, 0].sum(dim=-1) > 0
    batch = generated.shape[0]
    corr = _masked_pearson_per_sample(
        generated[:, 0].float().reshape(batch, -1),
        target[:, 0].float().reshape(batch, -1),
        weights[:, 0].reshape(batch, -1),
    )
    valid = has_ecg & torch.isfinite(corr)
    half_range = HRV_DB_HALF_RANGE if kind == "hrv" else (ECG_DB_MAX - ECG_DB_MIN) / 2.0
    # Over-time band correlations (does the ECG follow the night?), per window
    # with >= 32 supervised epochs: the ECG counterpart of EEG corr_<band>.
    time_mask = mask[:, 0, 0].float()
    enough = time_mask.sum(dim=-1) >= 32
    band_sums = {}
    for name, band in ecg_bands(kind).items():
        c = _masked_pearson_per_sample(
            ecg_band_series(generated, band, kind), ecg_band_series(target, band, kind), time_mask
        )
        ok = enough & torch.isfinite(c)
        band_sums[f"ecg_corr_{name}"] = (c[ok].sum(), ok.float().sum())
    return {
        **band_sums,
        "ecg_l1_all": ((error * weights).sum(), pixels),
        "ecg_l1_db": ((error * weights).sum() * half_range, pixels),
        "ecg_mse": (((generated - target).float().pow(2) * weights).sum(), pixels),
        "ecg_corr_all": (corr[valid].sum(), valid.float().sum()),
        "ecg_windows": (has_ecg.float().sum(), torch.tensor(float(mask.shape[0]), device=mask.device)),
    }


NREM_STAGES = (1, 2, 3, 4)
SWA_MIN_LEVEL_EPOCHS = 20      # 10 min of NREM for a window's SWA level
SWA_MIN_SLOPE_EPOCHS = 40      # and 20 min, spanning >= 1 h, for its decay slope
SWA_MIN_SLOPE_SPAN = 120


def swa_window_stats(
    generated: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, stage: torch.Tensor
) -> torch.Tensor:
    """Night-level slow-wave activity per window, generated and true.

    SWA = mean 0.5-4 Hz log power (dB) per epoch. Over the window's NREM epochs
    (stages 1-4, EEG supervised): its mean LEVEL and its linear DECAY SLOPE over
    time (dB per hour; the homeostatic decline). Validation windows start at the
    recording's first epoch, so they hold the first ~4.3 h, where SWA and its
    decline are concentrated.

    Returns ``[B, 6]``: gen level, true level, gen slope, true slope, has level,
    has slope (0/1). Levels are in dB relative to the normalisation centre;
    correlations across windows are unaffected by that offset.
    """
    half = (EEG_DB_MAX - EEG_DB_MIN) / 2.0
    bins = band_slice("delta", generated.shape[-2])
    gen = generated[:, 0, bins].float().mean(dim=1) * half      # [B, T] dB
    ref = target[:, 0, bins].float().mean(dim=1) * half
    w = ((mask[:, 0, 0] > 0) & torch.isin(stage.to(gen.device).long(),
          torch.tensor(NREM_STAGES, device=gen.device))).float()
    n = w.sum(dim=-1)
    count = n.clamp_min(1.0)
    gen_level = (gen * w).sum(-1) / count
    ref_level = (ref * w).sum(-1) / count
    hours = torch.arange(gen.shape[-1], device=gen.device, dtype=torch.float32) * 30.0 / 3600.0
    t_mean = (hours * w).sum(-1) / count
    tc = (hours - t_mean[:, None]) * w
    var_t = tc.pow(2).sum(-1).clamp_min(1e-9)
    gen_slope = (tc * gen).sum(-1) / var_t
    ref_slope = (tc * ref).sum(-1) / var_t
    idx = torch.arange(gen.shape[-1], device=gen.device, dtype=torch.float32)
    first = torch.where(w > 0, idx, torch.full_like(idx, 1e9)).min(dim=-1).values
    last = torch.where(w > 0, idx, torch.full_like(idx, -1.0)).max(dim=-1).values
    has_level = n >= SWA_MIN_LEVEL_EPOCHS
    has_slope = (n >= SWA_MIN_SLOPE_EPOCHS) & ((last - first) >= SWA_MIN_SLOPE_SPAN)
    return torch.stack(
        [gen_level, ref_level, gen_slope, ref_slope, has_level.float(), has_slope.float()], dim=1
    )


def swa_summary(rows: np.ndarray, cohorts: list[str], min_cohort: int = 20) -> dict[str, float]:
    """Across-window agreement of SWA level and slope.

    ``*_corr`` pools every window (cohort differences included); ``*_corr_within``
    is the per-cohort Pearson averaged with window-count weights over cohorts
    with >= ``min_cohort`` windows -- the harder test, since a model that only
    knows each cohort's typical SWA scores well pooled but ~0 within.
    """
    out: dict[str, float] = {}
    cohorts_arr = np.asarray(cohorts)
    for name, (g, r, flag) in {"level": (0, 1, 4), "slope": (2, 3, 5)}.items():
        keep = rows[:, flag] > 0
        a, b, c = rows[keep, g], rows[keep, r], cohorts_arr[keep]
        out[f"swa_{name}_windows"] = float(keep.sum())
        if keep.sum() >= 3 and a.std() > 0 and b.std() > 0:
            out[f"swa_{name}_corr"] = float(np.corrcoef(a, b)[0, 1])
        total, weight = 0.0, 0
        for cohort in np.unique(c):
            m = c == cohort
            if m.sum() >= min_cohort and a[m].std() > 0 and b[m].std() > 0:
                total += float(np.corrcoef(a[m], b[m])[0, 1]) * int(m.sum())
                weight += int(m.sum())
        if weight:
            out[f"swa_{name}_corr_within"] = total / weight
        if name == "slope" and keep.any():
            out["swa_slope_true_dbh"] = float(b.mean())
            out["swa_slope_gen_dbh"] = float(a.mean())
    return out


def _band_correlation(
    generated: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, band: str
) -> torch.Tensor:
    """Pearson correlation of per-epoch band power, averaged over the batch."""
    bins = band_slice(band, generated.shape[-2])
    gen = generated[:, :, bins].mean(dim=(1, 2))
    ref = target[:, :, bins].mean(dim=(1, 2))
    weights = mask[:, 0, 0]
    count = weights.sum(dim=-1).clamp_min(1.0)
    gen_mean = (gen * weights).sum(dim=-1) / count
    ref_mean = (ref * weights).sum(dim=-1) / count
    gen_centered = (gen - gen_mean[:, None]) * weights
    ref_centered = (ref - ref_mean[:, None]) * weights
    covariance = (gen_centered * ref_centered).sum(dim=-1)
    denominator = (
        gen_centered.pow(2).sum(dim=-1).sqrt() * ref_centered.pow(2).sum(dim=-1).sqrt()
    )
    return (covariance / denominator.clamp_min(1e-6)).mean()


@torch.no_grad()
def run_validation(
    cfg: TrainConfig,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    loader,
    device: torch.device,
    step: int,
    wandb_run=None,
) -> dict[str, float]:
    """Sample the validation set and score it against the true spectrograms."""
    rng_state = _capture_rng_state()
    try:
        totals: dict[str, torch.Tensor] = {}
        ecg_totals: dict[str, torch.Tensor] = {}
        preview_paths: dict[str, Path] = {}
        # Preview windows: one per cohort, only windows with real ground truth
        # (EEG, and ECG when the model generates it -- bwh/mgh have none, and
        # sort first). Chosen deterministically, so every evaluation shows the
        # same windows and the images form a trajectory.
        preview = {"model": [], "ema": []}
        preview_cohorts: set[str] = set()
        # per-window SWA stats for the night-level metrics (swa_summary)
        swa_rows: dict[str, list[np.ndarray]] = {"model": [], "ema": []}
        swa_cohorts: list[str] = []
        batches = 0
        for index, batch in enumerate(loader):
            if cfg.eval_batches > 0 and index >= cfg.eval_batches:
                break
            # spec is [B, C, F, T]; mask is per channel. Validation keeps the EEG
            # rails (eeg_rail_mask False) for comparability with earlier runs.
            spec, spec_mask = spectrogram_target(batch, device, cfg.crop_len)
            eeg, mask = spec[:, :1], spec_mask[:, :1]
            breath = batch["breath"].to(device, non_blocking=True)
            noise = fixed_noise(
                cfg, eeg.shape[0], cfg.eval_seed + index * 1000, device, torch.float32
            )
            breath_mask = (
                batch["breath_mask"].to(device, non_blocking=True)
                if (cfg.breath_artifact_mask or cfg.breath_flat_mask)
                and "breath_mask" in batch
                else None
            )
            chosen = []
            if is_main() and cfg.sample_count > 0:
                for i, cohort in enumerate(batch["dataset"]):
                    if len(preview_cohorts) >= cfg.sample_count:
                        break
                    if cohort in preview_cohorts or spec_mask[i, 0].sum() == 0:
                        continue
                    if spec.shape[1] > 1 and spec_mask[i, 1].sum() == 0:
                        continue
                    chosen.append(i)
                    preview_cohorts.add(cohort)
            for tag, network in (("model", model), ("ema", ema_model)):
                generated_all = generate(
                    cfg,
                    network,
                    breath,
                    cfg.eval_sampling_steps,
                    cfg.eval_guidance_scale,
                    noise,
                    breath_mask=breath_mask,
                )
                if generated_all.shape[1] > 1:
                    for name, (num, den) in _ecg_metric_sums(
                        generated_all[:, 1:2], spec[:, 1:2], spec_mask[:, 1:2], cfg.ecg_kind
                    ).items():
                        for suffix, value in (("sum", num), ("count", den)):
                            key = f"val/{tag}/{name}:{suffix}"
                            ecg_totals[key] = ecg_totals.get(
                                key, torch.zeros((), device=device)
                            ) + value.detach().float()
                generated = generated_all[:, :1]
                scale = (EEG_DB_MAX - EEG_DB_MIN) / 2.0
                error = (generated - eeg).abs()
                metrics = {
                    f"val/{tag}/l1_db": _masked_mean(error * scale, mask),
                    f"val/{tag}/mse": _masked_mean((generated - eeg).pow(2), mask),
                    # l1_* are in the [-1, 1] spectrogram units b2b reports, so
                    # they line up with its test_fold_metrics/l1_* directly
                    # (l1_db = l1_all * 25).
                    f"val/{tag}/l1_all": _masked_mean(error, mask),
                }
                for band in B2B_BANDS:
                    bins = b2b_band_slice(band, eeg.shape[-2])
                    metrics[f"val/{tag}/l1_{band}"] = _masked_mean(
                        error[:, :, bins], mask
                    )
                for band in BANDS:
                    metrics[f"val/{tag}/corr_{band}"] = _band_correlation(
                        generated, eeg, mask, band
                    )
                # b2b-comparable metric definitions (see b2b_bandpower_corr)
                for band in B2B_BANDS:
                    metrics[f"val/{tag}/b2b_bandpower_corr_{band}"] = (
                        b2b_bandpower_corr(generated, eeg, mask, band)
                    )
                    metrics[f"val/{tag}/b2b_bandpower_corr_norm_{band}"] = (
                        b2b_bandpower_corr(generated, eeg, mask, band, normalized=True)
                    )
                    metrics[f"val/{tag}/b2b_corr_{band}"] = b2b_pixel_corr(
                        generated, eeg, mask, band
                    )
                metrics[f"val/{tag}/b2b_corr_all"] = b2b_pixel_corr(
                    generated, eeg, mask, None
                )
                if "stage" in batch:
                    swa_rows[tag].append(
                        swa_window_stats(generated, eeg, mask, batch["stage"]).cpu().numpy()
                    )
                    if tag == "model":
                        swa_cohorts.extend(batch["dataset"])
                if chosen:
                    preview[tag].append(
                        (generated_all[chosen].cpu(), spec[chosen].cpu(), breath[chosen].cpu(),
                         [f"{batch['dataset'][i]} {batch['uid'][i][:18]}" for i in chosen])
                    )
                for key, value in metrics.items():
                    totals[key] = totals.get(
                        key, torch.zeros((), device=device)
                    ) + value.detach().to(device=device, dtype=torch.float32)
            batches += 1
        if is_main() and preview["model"]:
            for tag, parts in preview.items():
                suffix = "" if tag == "model" else "_ema"
                path = Path(cfg.output_dir) / "samples" / f"val_sample{suffix}_{step:06d}.png"
                gen, ref, br = (torch.cat(x) for x in list(zip(*parts))[:3])
                labels = [label for part in parts for label in part[3]]
                _save_preview(gen, ref, br, path, cfg.crop_len, labels=labels, ecg_kind=cfg.ecg_kind)
                preview_paths[f"val_sample{suffix}"] = path
        if batches == 0:
            return {}
        keys = sorted(totals)
        ecg_keys = sorted(ecg_totals)
        values = torch.stack(
            [totals[key] for key in keys] + [ecg_totals[key] for key in ecg_keys]
        )
        denominator = torch.tensor(float(batches), device=device)
        if dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
        reduced = {
            key: float(value.cpu())
            for key, value in zip(keys, values[: len(keys)] / denominator.clamp_min(1.0))
        }
        summed = dict(zip(ecg_keys, values[len(keys) :]))
        for key in ecg_keys:
            if key.endswith(":sum"):
                base = key.removesuffix(":sum")
                reduced[base] = float(
                    (summed[key] / summed[f"{base}:count"].clamp_min(1.0)).cpu()
                )
        # Every rank joins the gather, even with no rows, or a collective would hang.
        local = {
            tag: np.concatenate(parts) if parts else np.zeros((0, 6), np.float32)
            for tag, parts in swa_rows.items()
        }
        gathered = [(local, swa_cohorts)]
        if dist.is_initialized():
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, (local, swa_cohorts))
        cohorts_all = [c for _, cs in gathered for c in cs]
        for tag in local:
            rows_all = np.concatenate([part[tag] for part, _ in gathered])
            if len(rows_all):
                for key, value in swa_summary(rows_all, cohorts_all).items():
                    reduced[f"val/{tag}/{key}"] = value
        if is_main():
            print(
                "[val] " + " ".join(f"{k}={v:.4f}" for k, v in reduced.items()),
                flush=True,
            )
            if preview_paths:
                print(
                    "[val-sample] "
                    + " ".join(f"{k}={v}" for k, v in preview_paths.items()),
                    flush=True,
                )
            if wandb_run is not None:
                try:
                    import wandb

                    payload: dict = {**reduced, "step": step}
                    for key, path in preview_paths.items():
                        payload[key] = wandb.Image(str(path))
                    wandb_run.log(payload)
                except Exception as exc:
                    print(f"[wandb] validation logging failed: {exc}", flush=True)
        return reduced
    finally:
        _restore_rng_state(rng_state)


def _save_preview(
    generated: torch.Tensor,
    target: torch.Tensor,
    breath: torch.Tensor,
    path: Path,
    crop_len: int,
    labels: list[str] | None = None,
    ecg_kind: str = "scalogram",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = generated.shape[0]
    with_ecg = generated.shape[1] > 1
    gen_db = denormalize_eeg_spectrogram(generated[:, 0].detach().float().cpu().numpy())
    ref_db = denormalize_eeg_spectrogram(target[:, 0].detach().float().cpu().numpy())
    breath_np = breath[:, 0].detach().float().cpu().numpy()
    rows = 5 if with_ecg else 3
    figure, axes = plt.subplots(
        rows, count, figsize=(6 * count, 3 * rows), squeeze=False, layout="constrained"
    )
    for index in range(count):
        for row, (data, title) in enumerate(
            ((gen_db[index], "generated"), (ref_db[index], "ground truth"))
        ):
            axis = axes[row][index]
            axis.imshow(
                data,
                aspect="auto",
                origin="lower",
                cmap="turbo",
                vmin=EEG_DB_MIN,
                vmax=EEG_DB_MAX,
                extent=(0, crop_len * 0.5, 0, SPECTROGRAM_FMAX),
            )
            axis.set_title(f"EEG {title}" + (f" | {labels[index]}" if labels else ""))
            axis.set_ylabel("Frequency (Hz)")
        if with_ecg:
            _plot_ecg_rows(axes, index, generated, target, crop_len, ecg_kind)
        axis = axes[rows - 1][index]
        minutes = np.arange(breath_np[index].shape[0]) / (10.0 * 60.0)
        axis.plot(minutes, breath_np[index], linewidth=0.3)
        axis.set_xlim(0, crop_len * 0.5)
        axis.set_title("breathing (condition)")
        axis.set_xlabel("Time (min)")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.png")
    figure.savefig(temporary, dpi=110)
    plt.close(figure)
    temporary.replace(path)


def _plot_ecg_rows(axes, index: int, generated, target, crop_len: int, kind: str = "scalogram") -> None:
    """Rows 2-3 of a preview: generated and true ECG (scalogram or HRV) on a log-frequency axis."""
    fmin, fmax = ECG_AXIS[kind]
    if kind == "hrv":
        ticks_hz, denorm, (vmin, vmax), name = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], denormalize_hrv_spectrogram, (-HRV_DB_HALF_RANGE, HRV_DB_HALF_RANGE), "HRV"
    else:
        ticks_hz, denorm, (vmin, vmax), name = [0.5, 1, 2, 5, 10, 20, 40], denormalize_ecg_scalogram, (ECG_DB_MIN, ECG_DB_MAX), "ECG"
    span = np.log(fmax / fmin)
    for row, (source, title) in enumerate(
        ((generated, "generated"), (target, "ground truth")), start=2
    ):
        data = denorm(source[index, 1].detach().float().cpu().numpy())
        axis = axes[row][index]
        axis.imshow(
            data,
            aspect="auto",
            origin="lower",
            cmap="turbo",
            vmin=vmin,
            vmax=vmax,
            extent=(0, crop_len * 0.5, 0, 1),
        )
        axis.set_yticks([np.log(f / fmin) / span for f in ticks_hz])
        axis.set_yticklabels([f"{f:g}" for f in ticks_hz])
        axis.set_title(f"{name} {title}")
        axis.set_ylabel("Frequency (Hz, log)")


@torch.no_grad()
def run_sample_preview(
    cfg: TrainConfig,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    eeg: torch.Tensor,
    breath: torch.Tensor,
    device: torch.device,
    step: int,
    wandb_run=None,
) -> tuple[Path | None, Path | None]:
    count = min(cfg.sample_count, breath.shape[0])
    if count <= 0:
        raise ValueError("sample preview requires a non-empty batch")
    rng_state = _capture_rng_state()
    model_path = None
    ema_path = None
    try:
        breath = breath[:count].detach()
        eeg = eeg[:count].detach()
        noise = fixed_noise(
            cfg, count, cfg.sample_seed + step * 1000, device, torch.float32
        )
        model_samples = generate(
            cfg,
            model,
            breath,
            cfg.sample_sampling_steps,
            cfg.sample_guidance_scale,
            noise,
        )
        ema_samples = generate(
            cfg,
            ema_model,
            breath,
            cfg.sample_sampling_steps,
            cfg.sample_guidance_scale,
            noise,
        )
        if is_main():
            sample_dir = Path(cfg.output_dir) / "samples"
            model_path = sample_dir / f"sample_{step:06d}.png"
            ema_path = sample_dir / f"sample_ema_{step:06d}.png"
            _save_preview(model_samples, eeg, breath, model_path, cfg.crop_len, ecg_kind=cfg.ecg_kind)
            _save_preview(ema_samples, eeg, breath, ema_path, cfg.crop_len, ecg_kind=cfg.ecg_kind)
            print(
                f"[sample] step={step} windows={count} "
                f"model={model_path} ema={ema_path}",
                flush=True,
            )
            if wandb_run is not None:
                try:
                    import wandb

                    wandb_run.log(
                        {
                            "sample": wandb.Image(str(model_path)),
                            f"sample_ema_{cfg.ema_decay:g}": wandb.Image(str(ema_path)),
                            "step": step,
                        }
                    )
                except Exception as exc:
                    print(
                        f"[wandb] sample preview logging failed at step={step}: {exc}",
                        flush=True,
                    )
        if dist.is_initialized():
            dist.barrier()
        return model_path, ema_path
    finally:
        _restore_rng_state(rng_state)
