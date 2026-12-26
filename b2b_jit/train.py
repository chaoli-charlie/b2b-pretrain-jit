"""Step-based DDP training loop, mirroring ``fresco/train.py``."""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import TrainConfig
from .data import (
    build_datasets,
    check_training_data,
    infinite,
    make_loader,
    spectrogram_target,
)
from .diffusion import training_loss
from .model import Breath2EEGDenoiser, DualDecoderDenoiser
from .perceptual import SpectrogramLPIPS
from .online_eval import (
    run_sample_preview,
    run_validation,
    sample_preview_due,
    validation_due,
)
from .utils import (
    amp_dtype,
    atomic_torch_save,
    is_main,
    rank,
    seed_all,
    unwrap,
    update_ema,
    warmup_constant_lr,
    world_size,
)


def build_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
    no_decay_names: tuple[str, ...] = ("null_breath_token",),
) -> list[dict]:
    """Split parameters so weight decay skips the ones it would only harm.

    Matches timm's ``param_groups_weight_decay`` (what b2b-pretrain-charlie uses):
    parameters with ndim <= 1 -- RMSNorm gains and every bias -- are exempt, as is
    the learned null-condition token, the analogue of a cls/mask token that MAE
    also exempts. Decaying norm gains pulls them toward zero and fights the
    normalisation itself; this mattered nowhere while weight_decay was 0.0.
    """
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if weight_decay == 0.0:
        return [{"params": [p for _, p in trainable], "weight_decay": 0.0}]
    decay, no_decay = [], []
    for name, parameter in trainable:
        exempt = (
            parameter.ndim <= 1
            or name.endswith(".bias")
            or any(part in name for part in no_decay_names)
        )
        (no_decay if exempt else decay).append(parameter)
    groups = []
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    return groups


def init_dist() -> tuple[torch.device, int]:
    if not torch.cuda.is_available():
        raise RuntimeError("b2b-jit training requires CUDA")
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group("nccl", timeout=timedelta(hours=6))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    else:
        local_rank = 0
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank), local_rank


def build_model(cfg: TrainConfig) -> Breath2EEGDenoiser | DualDecoderDenoiser:
    if cfg.model_arch == "dual_decoder":
        return DualDecoderDenoiser(
            freq_bins=cfg.freq_bins,
            time_bins=cfg.crop_len,
            patch_freq=cfg.eeg_patch_freq,
            patch_time=cfg.eeg_patch_time,
            breath_fs=cfg.breath_fs,
            epoch_seconds=cfg.epoch_seconds,
            breath_patch_epochs=cfg.breath_patch_epochs,
            hidden_size=cfg.hidden_size,
            depth_double=cfg.depth_double,
            hrv_decoder_depth=cfg.hrv_decoder_depth,
            breath_preamble_depth=cfg.breath_preamble_depth,
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            mlp_ratio=cfg.mlp_ratio,
            pca_channels=cfg.pca_channels,
            final_layer_zero=cfg.final_layer_zero,
            rms_affine=cfg.rms_affine,
            qk_norm=cfg.qk_norm,
            attention_impl=cfg.attention_impl,
            time_conditioning=cfg.time_conditioning,
            breath_bottleneck=cfg.breath_bottleneck,
        )
    return Breath2EEGDenoiser(
        freq_bins=cfg.freq_bins,
        time_bins=cfg.crop_len,
        patch_freq=cfg.eeg_patch_freq,
        patch_time=cfg.eeg_patch_time,
        in_channels=cfg.spec_channels,
        breath_fs=cfg.breath_fs,
        epoch_seconds=cfg.epoch_seconds,
        breath_patch_epochs=cfg.breath_patch_epochs,
        hidden_size=cfg.hidden_size,
        depth_double=cfg.depth_double,
        breath_preamble_depth=cfg.breath_preamble_depth,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        mlp_ratio=cfg.mlp_ratio,
        pca_channels=cfg.pca_channels,
        final_layer_zero=cfg.final_layer_zero,
        rms_affine=cfg.rms_affine,
        qk_norm=cfg.qk_norm,
        attention_impl=cfg.attention_impl,
        time_conditioning=cfg.time_conditioning,
        breath_bottleneck=cfg.breath_bottleneck,
    )


def freeze_known_unused_parameters(model: Breath2EEGDenoiser) -> list[str]:
    """Freeze branches that never reach the EEG output.

    The last double-stream block's breathing half is written but never read, so
    DDP would otherwise wait on gradients that do not exist. FRESCO does the same
    for its final text stream.
    """
    modules = []
    if isinstance(model, DualDecoderDenoiser):
        # each decoder's last block writes a breathing half nobody reads
        for dec in model.decoders:
            if dec.blocks:
                final = dec.blocks[-1]
                modules.extend([final.br_norm2, final.br_proj, final.br_mlp])
            if not model.time_conditioning:
                modules.append(dec.t_embed)
    else:
        if model.blocks:
            final = model.blocks[-1]
            modules.extend([final.br_norm2, final.br_proj, final.br_mlp])
        if not model.time_conditioning:
            modules.append(model.t_embed)
    frozen_ids = {id(parameter) for module in modules for parameter in module.parameters()}
    frozen: list[str] = []
    for name, parameter in model.named_parameters():
        if id(parameter) in frozen_ids:
            parameter.requires_grad_(False)
            frozen.append(name)
    return frozen


def maybe_wandb(cfg: TrainConfig):
    if (
        not cfg.wandb_enabled
        or not is_main()
        or os.environ.get("WANDB_MODE") == "disabled"
    ):
        return None
    try:
        if cfg.wandb_base_url:
            os.environ.setdefault("WANDB_BASE_URL", cfg.wandb_base_url)
        if "WANDB_API_KEY" not in os.environ and cfg.wandb_api_key_file:
            key_path = Path(cfg.wandb_api_key_file)
            if key_path.is_file():
                os.environ["WANDB_API_KEY"] = key_path.read_text(
                    encoding="utf-8"
                ).strip()
        import wandb

        if cfg.wandb_required and os.environ.get("WANDB_MODE", "online") != "online":
            raise RuntimeError(
                f"WANDB_MODE={os.environ.get('WANDB_MODE')!r} but wandb_required=true "
                "expects live logging to the web UI; unset WANDB_MODE or set "
                "wandb_required=false"
            )
        run_id_path = Path(cfg.output_dir) / "wandb_run_id.txt"
        run_id = os.environ.get("WANDB_RUN_ID")
        if not run_id and run_id_path.is_file():
            run_id = run_id_path.read_text(encoding="utf-8").strip() or None
        run = wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.project,
            name=cfg.run_name,
            id=run_id,
            resume="allow" if run_id else None,
            config=cfg.to_dict(),
        )
        # Use our own "step" field as the x-axis instead of wandb's internal
        # counter. wandb drops any log whose internal step is <= the last one it
        # saw, so after a preemption (checkpoint at 5000, wandb already at 5100)
        # the replayed steps would vanish silently. With a custom step metric the
        # points land at the right x and nothing is lost.
        run.define_metric("step")
        run.define_metric("*", step_metric="step")
        run_id_path.write_text(f"{run.id}\n", encoding="utf-8")
        return run
    except Exception as exc:
        if cfg.wandb_required:
            raise RuntimeError(
                f"wandb init failed and wandb_required=true: {exc}. Fix credentials or "
                "network, or set wandb_required=false / pass --no-wandb to train without "
                "logging."
            ) from exc
        print(f"[wandb] disabled after initialization error: {exc}", flush=True)
        return None


def _local_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def _checkpoint_step(path: Path) -> int | None:
    try:
        return int(path.stem.removeprefix("checkpoint_"))
    except ValueError:
        return None


def latest_checkpoint(cfg: TrainConfig) -> Path | None:
    checkpoints = sorted((Path(cfg.output_dir) / "checkpoints").glob("checkpoint_*.pt"))
    return checkpoints[-1] if checkpoints else None


def resolve_resume_checkpoint(cfg: TrainConfig) -> Path | None:
    local = latest_checkpoint(cfg)
    if cfg.resume_from:
        return local if cfg.resume_from == "latest" else Path(cfg.resume_from)
    return local if cfg.auto_resume else None


def _load_model_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        prefix = "_orig_mod."
        if not any(key.startswith(prefix) for key in state):
            raise
        model.load_state_dict(
            {key.removeprefix(prefix): value for key, value in state.items()},
            strict=True,
        )


def load_checkpoint(
    cfg: TrainConfig,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    device: torch.device,
) -> tuple[int, dict | None]:
    path = resolve_resume_checkpoint(cfg)
    if path is None:
        return 0, None
    if not path.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    _load_model_state(model, checkpoint["model"])
    _load_model_state(ema_model, checkpoint["ema"])
    step = int(checkpoint["step"])
    states = checkpoint.get("rng_states")
    if cfg.reset_rng_on_resume or not states or len(states) != world_size():
        seed_all(cfg.seed + step)
        rng_status = "reseeded"
    else:
        state = states[rank()]
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
        rng_status = "restored"
    if is_main():
        print(f"[resume] {path} step={step} rng={rng_status}", flush=True)
    return step, checkpoint.get("optimizer")


def save_checkpoint(
    cfg: TrainConfig,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
) -> None:
    local_state = _local_rng_state()
    states = [local_state]
    if dist.is_initialized():
        states = [None] * world_size()
        dist.all_gather_object(states, local_state)
    if not is_main():
        return
    checkpoint_dir = Path(cfg.output_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"checkpoint_{step:06d}.pt"
    atomic_torch_save(
        {
            "step": step,
            "model": unwrap(model).state_dict(),
            "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg.to_dict(),
            "rng_states": states,
        },
        path,
    )
    checkpoints = sorted(checkpoint_dir.glob("checkpoint_*.pt"))
    if cfg.save_keep <= 0:
        return
    recent = set(checkpoints[-cfg.save_keep :])
    for old in checkpoints:
        old_step = _checkpoint_step(old)
        milestone = (
            cfg.save_keep_every > 0
            and old_step is not None
            and old_step % cfg.save_keep_every == 0
        )
        if old not in recent and not milestone:
            old.unlink()


def best_metric_path(cfg: TrainConfig) -> Path:
    return Path(cfg.output_dir) / "best_metric.json"


def load_best_metric(cfg: TrainConfig) -> float | None:
    """The best validation score seen so far, or None.

    Persisted next to the checkpoints so a preemption and requeue resumes the
    comparison instead of re-anointing the first checkpoint it evaluates.
    """
    path = best_metric_path(cfg)
    if not path.is_file():
        return None
    try:
        return float(json.loads(path.read_text())["value"])
    except (ValueError, KeyError, OSError, json.JSONDecodeError):
        print(f"[best] ignoring unreadable {path}", flush=True)
        return None


def maybe_save_best_checkpoint(
    cfg: TrainConfig,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    step: int,
    metrics: dict[str, float],
    best_so_far: float | None,
) -> float | None:
    """Keep the checkpoint that scores best on the selection set.

    Written as ``best_checkpoint.pt`` -- deliberately NOT matching the
    ``checkpoint_*.pt`` glob that save_keep prunes, so it survives however long
    the run continues. It carries no optimizer or RNG state: this file is for
    downstream evaluation, not for resuming.
    """
    if not cfg.best_metric:
        return best_so_far
    value = metrics.get(cfg.best_metric)
    if value is None:
        if is_main():
            print(
                f"[best] metric {cfg.best_metric!r} absent from validation output; "
                f"available: {sorted(metrics)[:6]}...",
                flush=True,
            )
        return best_so_far
    if not math.isfinite(value):
        if is_main():
            print(f"[best] skipping non-finite {cfg.best_metric}={value}", flush=True)
        return best_so_far

    better = (
        best_so_far is None
        or (value < best_so_far if cfg.best_metric_mode == "min" else value > best_so_far)
    )
    if not better:
        if is_main():
            print(
                f"[best] step={step} {cfg.best_metric}={value:.4f} "
                f"(best {best_so_far:.4f}, kept)",
                flush=True,
            )
        return best_so_far

    if is_main():
        checkpoint_dir = Path(cfg.output_dir) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        atomic_torch_save(
            {
                "step": step,
                "model": unwrap(model).state_dict(),
                "ema": ema_model.state_dict(),
                "config": cfg.to_dict(),
                "metric": cfg.best_metric,
                "metric_mode": cfg.best_metric_mode,
                "metric_value": value,
                "metrics": metrics,
            },
            checkpoint_dir / "best_checkpoint.pt",
        )
        previous = "none" if best_so_far is None else f"{best_so_far:.4f}"
        print(
            f"[best] step={step} {cfg.best_metric}={value:.4f} "
            f"(was {previous}) -> best_checkpoint.pt",
            flush=True,
        )
        payload = {
            "value": value,
            "step": step,
            "metric": cfg.best_metric,
            "metric_mode": cfg.best_metric_mode,
        }
        best_metric_path(cfg).write_text(json.dumps(payload, indent=2))
    return value


def should_save_checkpoint(cfg: TrainConfig, step: int) -> bool:
    return (cfg.ckpt_every > 0 and step % cfg.ckpt_every == 0) or (
        cfg.resume_ckpt_every > 0 and step % cfg.resume_ckpt_every == 0
    )


def _reduce_metrics(totals: dict[str, torch.Tensor], count: int) -> dict[str, float]:
    if not totals:
        return {}
    keys = sorted(totals)
    values = torch.stack([totals[key] for key in keys])
    denominator = torch.tensor(float(count), device=values.device)
    if dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
    values = values / denominator.clamp_min(1.0)
    return {key: float(value.cpu()) for key, value in zip(keys, values)}


def train(cfg: TrainConfig) -> None:
    cfg.resolve()
    check_training_data(cfg)
    device, local_rank = init_dist()
    seed_all(cfg.seed)
    dtype = amp_dtype(cfg.amp_dtype)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if cfg.spec_channels > 1 and is_main():
        print(
            f"[modality] exclusive={cfg.exclusive_modality_training} "
            f"ecg_target_prob={cfg.ecg_target_prob} ecg_loss_weight={cfg.ecg_loss_weight}",
            flush=True,
        )
    if (cfg.corr_loss_weight > 0 or cfg.tdiff_loss_weight > 0) and is_main():
        print(
            f"[corr] band-power correlation weight={cfg.corr_loss_weight} "
            f"domain={cfg.corr_domain} t_threshold={cfg.corr_t_threshold} | "
            f"temporal-difference weight={cfg.tdiff_loss_weight} "
            f"domain={cfg.tdiff_domain} t_threshold={cfg.tdiff_t_threshold}",
            flush=True,
        )
    perceptual = None
    if cfg.lpips_weight > 0:
        # Built before the model touches the GPU so a missing weights cache fails
        # here rather than mid-training; the weights must already be cached
        # locally because compute nodes may have no outbound network.
        perceptual = SpectrogramLPIPS(
            net=cfg.lpips_net, resolution=cfg.lpips_resolution, mode=cfg.lpips_mode,
            band_height=cfg.lpips_band_height, band_weights=cfg.lpips_band_weights,
            freq_bins=cfg.freq_bins,
        ).to(device)
        if cfg.compile_model:
            # VGG otherwise runs eagerly outside the model's compiled graph.
            # Measured on L40S at micro_batch 64: 588 -> 412 ms/step and 3.8 GB
            # less peak memory, which beats halving lpips_resolution (446 ms) at
            # no cost to the perceptual signal.
            perceptual.model = torch.compile(perceptual.model)
        if is_main():
            print(
                f"[perceptual] LPIPS({cfg.lpips_net}) weight={cfg.lpips_weight} "
                f"resolution={cfg.lpips_resolution or 'native'} mode={cfg.lpips_mode}"
                + (f" (band_height={cfg.lpips_band_height} weights={list(cfg.lpips_band_weights) or 'equal'})"
                   if cfg.lpips_mode == "bands" else "")
                + " "
                f"t_threshold={cfg.percept_t_threshold}"
                + (
                    f" | ECG weight={cfg.lpips_weight if cfg.ecg_lpips_weight is None else cfg.ecg_lpips_weight}"
                    if cfg.spec_channels > 1
                    else ""
                ),
                flush=True,
            )
    model = build_model(cfg).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    start_step, optimizer_state = load_checkpoint(cfg, model, ema_model, device)
    if not cfg.ddp_find_unused_parameters:
        frozen = freeze_known_unused_parameters(model)
        if is_main() and frozen:
            print(
                f"[ddp] froze {len(frozen)} permanently unused parameters", flush=True
            )
    if is_main():
        parameters = sum(p.numel() for p in model.parameters())
        print(
            json.dumps(
                {
                    "parameters": parameters,
                    "eeg_tokens": model.grid_freq * model.grid_time,
                    "breath_tokens": model.breath_seq_len,
                    "crop_len": cfg.crop_len,
                }
            ),
            flush=True,
        )

    if cfg.compile_model:
        model = torch.compile(model)
    if world_size() > 1:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=cfg.ddp_find_unused_parameters,
            gradient_as_bucket_view=True,
            static_graph=not cfg.ddp_find_unused_parameters,
        )
    param_groups = build_param_groups(model, cfg.weight_decay)
    if is_main():
        print(
            "[optim] "
            + " ".join(
                f"group{index}: {sum(p.numel() for p in g['params'])/1e6:.2f} M "
                f"wd={g['weight_decay']}"
                for index, g in enumerate(param_groups)
            ),
            flush=True,
        )
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.learning_rate,
        betas=(0.9, cfg.adam_beta2),
        fused=torch.cuda.is_available(),
    )
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    train_dataset, val_dataset = build_datasets(cfg)
    train_loader = make_loader(cfg, train_dataset, train=True)
    val_loader = make_loader(cfg, val_dataset, train=False)
    if is_main():
        print(
            f"[data] train windows={len(train_dataset)} "
            f"val windows={len(val_dataset)}",
            flush=True,
        )
        if cfg.split_mode == "explicit":
            note = (
                f"subject-level {cfg.holdout_frac:.0%} of train.* "
                f"(seed {cfg.holdout_seed})"
                if cfg.val_split_part == "holdout"
                else f"{cfg.val_split_part}.* scored directly"
            )
            print(
                f"[split] mode=explicit fold={cfg.var_split} "
                f"train=train.* validation={note}",
                flush=True,
            )
        elif cfg.var_split:
            print(
                f"[split] mode=exclude fold={cfg.var_split} "
                f"train=everything minus test.* (visit-expanded) "
                f"validation=test.*",
                flush=True,
            )
    steps_per_epoch = max(len(train_loader) // cfg.grad_accum_steps, 1)
    data_iterator = infinite(train_loader, start_epoch=start_step // steps_per_epoch)
    wandb_run = maybe_wandb(cfg)

    start_time = time.time()
    last_log_time = start_time
    last_log_step = start_step
    best_metric_value = load_best_metric(cfg)
    if cfg.best_metric and is_main():
        seen = "none yet" if best_metric_value is None else f"{best_metric_value:.4f}"
        print(
            f"[best] selecting on {cfg.best_metric} ({cfg.best_metric_mode}), "
            f"best so far: {seen}",
            flush=True,
        )
    metric_totals: dict[str, torch.Tensor] = {}
    metric_count = 0
    timing_totals = {key: 0.0 for key in ("data_s", "h2d_s", "train_s", "opt_s")}
    optimizer.zero_grad(set_to_none=True)
    eeg = breath = None

    # stop_after_step ends training early while keeping num_steps' LR schedule,
    # so a short run is step-for-step comparable with a full one up to there.
    end_step = min(cfg.num_steps, cfg.stop_after_step) if cfg.stop_after_step > 0 else cfg.num_steps
    for step_index in range(start_step, end_step):
        step_data = step_h2d = step_train = 0.0
        for accumulation_index in range(cfg.grad_accum_steps):
            tick = time.time()
            batch = next(data_iterator)
            after_data = time.time()
            # [B, 1, F, T] EEG, or [B, 2, F, T] [EEG, ECG] with ecg_channel set;
            # the mask is per channel (see data.spectrogram_target).
            eeg, valid_mask = spectrogram_target(
                batch,
                device,
                cfg.crop_len,
                mask_padded=cfg.mask_padded_loss,
                eeg_rail_mask=cfg.eeg_rail_mask,
            )
            breath = batch["breath"].to(device, non_blocking=True)
            breath_mask = (
                batch["breath_mask"].to(device, non_blocking=True)
                if (cfg.breath_artifact_mask or cfg.breath_flat_mask)
                else None
            )
            after_h2d = time.time()
            # DDP with static_graph=True fails on no_sync() during gradient
            # accumulation ("expect_autograd_hooks_ INTERNAL ASSERT FAILED",
            # reducer.cpp, torch 2.5). There, all-reduce every micro-step
            # instead: the accumulated gradient is the same, only the
            # communication differs.
            sync_context = (
                model.no_sync()
                if hasattr(model, "no_sync")
                and accumulation_index < cfg.grad_accum_steps - 1
                and cfg.ddp_find_unused_parameters
                else contextlib.nullcontext()
            )
            with (
                sync_context,
                torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32),
            ):
                loss, metrics, _ = training_loss(
                    model,
                    eeg,
                    breath,
                    valid_mask=valid_mask,
                    breath_mask=breath_mask,
                    cond_drop_rate=cfg.cond_drop_rate,
                    t_lognorm_mu=cfg.t_lognorm_mu,
                    t_lognorm_sigma=cfg.t_lognorm_sigma,
                    noise_scale=cfg.noise_scale,
                    perceptual=perceptual,
                    perceptual_weight=cfg.lpips_weight,
                    percept_t_threshold=cfg.percept_t_threshold,
                    corr_weight=cfg.corr_loss_weight,
                    corr_t_threshold=cfg.corr_t_threshold,
                    corr_domain=cfg.corr_domain,
                    tdiff_weight=cfg.tdiff_loss_weight,
                    tdiff_t_threshold=cfg.tdiff_t_threshold,
                    tdiff_domain=cfg.tdiff_domain,
                    ecg_weight=cfg.ecg_loss_weight,
                    ecg_perceptual_weight=cfg.ecg_lpips_weight,
                    exclusive_modality=cfg.exclusive_modality_training,
                    ecg_target_prob=cfg.ecg_target_prob,
                    ecg_corr_weight=cfg.ecg_corr_loss_weight,
                    ecg_corr_t_threshold=cfg.ecg_corr_t_threshold,
                    ecg_corr_min_epochs=cfg.ecg_corr_min_epochs,
                    ecg_kind=cfg.ecg_kind,
                )
                loss = loss / cfg.grad_accum_steps
            loss.backward()
            after_train = time.time()
            for key, value in metrics.items():
                metric_totals[key] = (
                    metric_totals.get(key, torch.zeros((), device=device))
                    + value.detach()
                )
            metric_count += 1
            step_data += after_data - tick
            step_h2d += after_h2d - after_data
            step_train += after_train - after_h2d

        optimizer_tick = time.time()
        learning_rate = warmup_constant_lr(
            step_index, cfg.num_steps, cfg.warmup_steps, cfg.learning_rate
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        parameters = [
            parameter for parameter in model.parameters() if parameter.grad is not None
        ]
        if cfg.max_grad_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.max_grad_norm)
        elif (step_index + 1) % cfg.log_every == 0 and parameters:
            grad_norm = torch.linalg.vector_norm(
                torch.stack(
                    [
                        torch.linalg.vector_norm(parameter.grad.detach(), 2)
                        for parameter in parameters
                    ]
                ),
                2,
            )
        else:
            grad_norm = None
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        update_ema(ema_model, model, cfg.ema_decay)
        if cfg.debug_timing:
            torch.cuda.synchronize(device)
        timing_totals["data_s"] += step_data
        timing_totals["h2d_s"] += step_h2d
        timing_totals["train_s"] += step_train
        timing_totals["opt_s"] += time.time() - optimizer_tick

        step = step_index + 1
        if step % cfg.log_every == 0:
            reduced = _reduce_metrics(metric_totals, metric_count)
            now = time.time()
            interval_steps = step - last_log_step
            log = {
                **reduced,
                "step": step,
                "lr": learning_rate,
                "grad_norm": float(grad_norm) if grad_norm is not None else 0.0,
                "steps_per_second": (step - start_step) / max(now - start_time, 1e-6),
                "interval_steps_per_second": interval_steps
                / max(now - last_log_time, 1e-6),
            }
            log.update(
                {
                    key: value / max(interval_steps, 1)
                    for key, value in timing_totals.items()
                }
            )
            if is_main():
                print(json.dumps(log), flush=True)
                if wandb_run:
                    # `log` already carries "step"; see define_metric in maybe_wandb.
                    wandb_run.log(log)
            metric_totals = {}
            metric_count = 0
            timing_totals = {key: 0.0 for key in timing_totals}
            last_log_time = now
            last_log_step = step

        if should_save_checkpoint(cfg, step):
            save_checkpoint(cfg, model, ema_model, optimizer, step)
        if sample_preview_due(cfg, step):
            run_sample_preview(
                cfg, model, ema_model, eeg, breath, device, step, wandb_run
            )
        if validation_due(cfg, step):
            torch.cuda.empty_cache()
            val_metrics = run_validation(
                cfg, model, ema_model, val_loader, device, step, wandb_run
            )
            best_metric_value = maybe_save_best_checkpoint(
                cfg, model, ema_model, step, val_metrics, best_metric_value
            )
            torch.cuda.empty_cache()

    if (
        cfg.save_final_checkpoint
        and end_step > start_step
        and not should_save_checkpoint(cfg, end_step)
    ):
        save_checkpoint(cfg, model, ema_model, optimizer, end_step)
    if wandb_run:
        wandb_run.finish()
    if dist.is_initialized():
        dist.destroy_process_group()


def _parse_override(item: str) -> tuple[str, object]:
    if "=" not in item:
        raise argparse.ArgumentTypeError("overrides must use KEY=VALUE")
    import yaml

    key, raw_value = item.split("=", 1)
    return key, yaml.safe_load(raw_value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the breathing-to-EEG x-prediction diffusion model"
    )
    parser.add_argument("--config", required=True, help="YAML training configuration")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any TrainConfig field; may be repeated",
    )
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.update_from_mapping(dict(_parse_override(item) for item in args.set))
    if args.no_wandb:
        cfg.wandb_enabled = False
    train(cfg)


if __name__ == "__main__":
    main()
