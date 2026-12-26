from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


# Datasets that the b2b pipeline pretrains on, with the breathing channels each of
# them provides.  Mirrors DATASET_CHANNELS in b2b-pretrain-charlie/main_pretrain_mage.py.
DATASET_CHANNELS: dict[str, list[str]] = {
    "shhs1": ["abdominal", "thorax", "airflow"],
    "shhs2": ["abdominal", "thorax", "airflow"],
    "mros1": ["abdominal", "thorax"],
    "mros2": ["abdominal", "thorax"],
    "mgh": ["abdominal", "thorax", "rf"],
    "wsc": ["abdominal", "thorax"],
    "mesa": ["abdominal", "thorax", "airflow"],
    "p18c": ["abdominal", "thorax", "airflowb"],
    "chat1": ["abdominal", "thorax", "airflow"],
    "chat2": ["abdominal", "thorax", "airflow"],
    "chat3": ["abdominal", "thorax", "airflow"],
    "sof": ["abdominal", "thorax"],
    "stages": ["abdominal", "thorax"],
    "cfs": ["abdominal", "thorax"],
    "nchsdb": ["abdominal", "thorax"],
    "ccshs": ["abdominal", "thorax"],
    "bwh": ["thorax"],
    # HSP subject sites and sleepfm. Their secondary breathing channel is
    # "chest", not "thorax" as in the NSRR cohorts.
    "I0002": ["abdominal", "chest"],
    "I0003": ["abdominal", "chest"],
    "I0004": ["abdominal", "chest"],
    "I0006": ["abdominal", "chest"],
    "S0001": ["abdominal", "chest"],
    "sleepfm": ["abdominal"],
}

# Directory name under the data root for each dataset. Almost everything is
# "<name>_new", but the HSP subject sites sit directly under the root with no
# suffix, so the name must never be built by blind concatenation -- and never
# un-built by blind slicing either ("I0002"[:-4] == "I0").
DATASET_FOLDERS: dict[str, str] = {
    name: name for name in ("I0002", "I0003", "I0004", "I0006", "S0001")
}


def dataset_folder(name: str) -> str:
    """Directory name for a dataset key ("shhs1" -> "shhs1_new")."""
    return DATASET_FOLDERS.get(name, f"{name}_new")


@dataclass
class TrainConfig:
    project: str = "b2b-jit"
    # W&B entity (team) to log to. None = the login's default entity, which
    # changed between runs (older runs: chaolicharlie-massachusetts-institute-of-
    # technology; later default: sarah04-massachusetts-institute-of-technology).
    wandb_entity: str | None = None
    run_name: str = "b2b-jit-pretrain"
    output_dir: str = "outputs/b2b-jit-pretrain"
    seed: int = 42
    wandb_enabled: bool = True
    # True => a failed wandb init aborts the run instead of training on unlogged.
    # For a long run, silently losing metrics is worse than failing at startup.
    wandb_required: bool = False
    wandb_base_url: str | None = None
    wandb_api_key_file: str | None = None

    # ---------------------------------------------------------------- data
    # Root holding <dataset>_new/{<breathing channel>,c4_m1_multitaper,stage}/*.npz.
    data_root: str | None = None
    # Single dataset (e.g. "shhs1_new") when use_all_data is false.
    dataroot: str = "shhs1_new"
    # Train on every dataset in DATASET_CHANNELS except held_out_datasets.
    use_all_data: bool = False
    held_out_datasets: list[str] = field(
        default_factory=lambda: ["wsc_new", "mesa_new", "cfs_new", "sof_new", "bwh_new"]
    )
    # Validation dataset name; defaults to the first held-out dataset (use_all_data)
    # or shhs2_new (single-dataroot runs).
    val_dataroot: str | None = None
    # 0 = use the whole validation set (the full held-out fold), as b2b does.
    val_max_recordings: int = 0
    breathing_channel: str = "abdominal"
    # Randomly pick among the breathing channels present for a recording (train only).
    breathing_channel_augment: bool = False
    eeg_channel: str = "c4_m1_multitaper"
    # Second generation target: the ECG scalogram, stacked as channel 1 of the
    # spectrogram image ([EEG, ECG], same 256 x crop_len grid, same patch
    # tokens). "" disables it and keeps the single-channel EEG model.
    # Recordings without an ECG file still train EEG, with the ECG loss masked.
    ecg_channel: str = ""
    # Resample breathing onto the EEG's time base when their lengths disagree
    # by a constant rate error (HSP I0002/I0006/S0001: 25/24 or ~1.008 long,
    # drifting up to ~20 min by morning). Off by default so existing configs
    # and resumed runs see unchanged data; see BUGS_TO_FIX.md.
    breath_timebase_fix: bool = False
    # Root of the fixed HSP re-extraction (b2b-pretrain-charlie/scripts/
    # extract_psg_sessions_v2.py), laid out <root>/<dataroot>/<channel>/. When
    # set, a breathing or EEG file found there replaces the original, per file;
    # anything missing falls back to data_root. None = original data only.
    v2_data_root: str | None = None
    # Probability of negating the breathing trace per training window
    # (b2b-pretrain-charlie --br_flip_prob; its trainsub_oodeval runs use 0.5).
    breath_flip_prob: float = 0.0
    # Label-frequency resampling of training recordings (charlie's
    # --resample_by_label_weight; see b2b_jit/resample.py): rare diseases and
    # medications are oversampled with weight max(1, sqrt(t / (f + f0))),
    # capped. Recordings without a label row keep weight 1.
    resample_by_label_weight: bool = False
    resample_nsrr_csv: str | None = None  # per-recording (dataset, filename, labels...)
    resample_hsp_csv: str | None = None  # wide per-session HSP CSV (BDSPPatientID, dis_*, med_*)
    resample_ref_t: float | None = None  # None = per-cohort median positive count
    resample_cap: float = 10.0
    resample_smooth_f0: float = 0.0
    # |breath/EEG length ratio - 1| at or below tol is left alone (NSRR files
    # differ by <0.1%); above max it is not a rate error and is left alone too.
    breath_timebase_tol: float = 0.003
    breath_timebase_max: float = 0.06
    # Directory of precomputed breathing traces (scripts/cache_breathing.py).
    # 86% of the per-window CPU cost is detect_motion_iterative recomputing an
    # identical result on every visit; the cache removes it. None = compute inline.
    breath_cache_dir: str | None = None
    # Held-out fold definition, as in b2b-pretrain-charlie's --var_split allds/0.
    # When set, recordings listed in <split_root>/<name>/test.<fold>.txt are removed
    # from training and become the validation set.
    var_split: str = ""
    split_root: str = "/orcd/data/dinaktbi/001/b2b/vars_of_interest_8"
    # How the fold defines the training set.
    #   "exclude"  -- b2b's behaviour: enumerate every recording in the training
    #                 datasets and drop the fold's test entries (visit-expanded).
    #                 Anything not named in test.<fold>.txt is trained on,
    #                 val.<fold>.txt included.
    #   "explicit" -- train on train.<fold>.txt as an allowlist, nothing else.
    split_mode: str = "exclude"
    # Which recordings validation scores, in "explicit" mode.
    #   "holdout" -- a subject-level slice carved out of train.<fold>.txt, so
    #                test.<fold>.txt stays untouched for the downstream probe.
    #                Required when val.<fold>.txt duplicates test.<fold>.txt,
    #                which it does for every allds_w_hsp_4fold variant.
    #   "val"/"test" -- score that fold file directly. Selecting a checkpoint on
    #                the same recordings the probe reports on biases the probe.
    val_split_part: str = "holdout"
    # Fraction of training SUBJECTS reserved for checkpoint selection.
    holdout_frac: float = 0.1
    holdout_seed: int = 0
    # Number of 30 s epochs per training window; also the spectrogram time length.
    crop_len: int = 512
    num_workers: int = 8
    dataloader_prefetch: int = 3
    # Recordings shorter than crop_len are zero-padded; padded epochs are excluded
    # from the loss and from the validation metrics.
    drop_short_recordings: bool = False

    # ------------------------------------------------------------ geometry
    freq_bins: int = 256
    eeg_patch_freq: int = 32
    eeg_patch_time: int = 8
    breath_fs: int = 10
    epoch_seconds: int = 30
    # Epochs covered by one breathing token (2 => 60 s => 256 tokens at crop_len 512).
    breath_patch_epochs: int = 2

    # --------------------------------------------------------------- model
    hidden_size: int = 768
    # 10 double-stream blocks => 151.8 M trainable, matching the 150.6 M of
    # b2b-pretrain-charlie's decoupled_nc_cls4_v1.
    depth_double: int = 10
    breath_preamble_depth: int = 2
    num_heads: int = 12
    head_dim: int = 64
    mlp_ratio: float = 2.6667
    # Bottleneck width of the patch embedders (FRESCO's `pca_channels`).
    pca_channels: int = 128
    # Breathing tokens through the pca_channels bottleneck (600 samples -> 128
    # -> hidden) or one direct projection (600 -> hidden, charlie's BBEncoder).
    breath_bottleneck: bool = True
    # "single": one denoiser over the [EEG, ECG] image (Breath2EEGDenoiser).
    # "dual_decoder": a shared, timestep-free breathing encoder and a separate
    # decoder per channel (DualDecoderDenoiser): EEG with depth_double blocks,
    # ECG/HRV with hrv_decoder_depth. Needs ecg_channel; not exclusive training.
    model_arch: str = "single"
    hrv_decoder_depth: int = 4
    final_layer_zero: bool = True
    attention_impl: str = "sdpa"
    qk_norm: bool = True
    rms_affine: bool = True
    # FRESCO builds a timestep embedding and then discards it; keep it wired here.
    time_conditioning: bool = True

    # ----------------------------------------------------------- diffusion
    t_lognorm_mu: float = -0.8
    t_lognorm_sigma: float = 0.8
    # Probability of replacing the breathing condition with the null token.
    cond_drop_rate: float = 0.1
    noise_scale: float = 2.0
    # Ignore zero-padded epochs when reducing the loss.
    mask_padded_loss: bool = True
    # Breathing-artefact masking. detect_motion_iterative already computes a
    # per-sample motion flag on its way to renormalising amplitude; when this is
    # on, that flag is aggregated to breathing tokens and the flagged ones are
    # replaced by the learned null token -- the same token condition dropout
    # uses, so the model already has a representation for "no breathing here".
    breath_artifact_mask: bool = False
    # Fraction of a token's span that must be artefact before the token drops.
    artifact_token_threshold: float = 0.5
    # Fraction of a window's tokens that may drop before the whole window is
    # excluded from the loss rather than trained on as near-unconditional.
    artifact_drop_frac: float = 0.5
    # Flat-signal (dead / detached belt) detection. Disjoint from the motion
    # mask: measured overlap under 0.6%, because the motion detector only sees
    # large excursions. Concentrated in specific recordings -- dataset means of
    # 1-5% but individual nights at 43-45% (nchsdb, I0002).
    breath_flat_mask: bool = False
    # A token is flat if its std falls below EITHER threshold: a fraction of the
    # recording's median token std, or an absolute value on the preprocessed
    # scale (where a healthy trace sits near 1).
    flat_rel_threshold: float = 0.1
    flat_abs_threshold: float = 0.02
    # EEG epoch quality: exclude saturated spectrogram columns from the LOSS
    # (the conditioning side is breathing, so this is a target-side mask).
    # Applies to training only -- validation stays unmasked so its metrics
    # remain comparable to earlier runs and to b2b.
    eeg_rail_mask: bool = False
    # Fraction of a column's frequency bins that must sit on the dB clip bounds
    # before the epoch is excluded.
    eeg_rail_frac: float = 0.5
    # Weight of the ECG channel relative to EEG in the velocity MSE (per
    # supervised pixel). The auxiliary LPIPS / corr / tdiff terms are EEG-only.
    ecg_loss_weight: float = 1.0
    # LPIPS weight on the ECG channel. None = same as lpips_weight; 0 = off.
    # Only used when lpips_weight > 0 (the LPIPS network is built from that).
    ecg_lpips_weight: float | None = None
    # Train ONE target channel per window (EEG or ECG); the other channel's input
    # is pure noise and carries no loss, so neither modality can be predicted
    # from the other -- only from breathing. Generation then runs once per
    # modality with the other held at noise. See diffusion.training_loss.
    # Remove each recording's ECG gain: subtract the night's median dB (over
    # non-flat epochs), re-centred on the population median, before clipping.
    ecg_gain_norm: bool = False
    # What ecg_channel holds: "scalogram" (ECG waveform CWT, 0.5-40 Hz,
    # ecg_scalograms) or "hrv" (heart-rate-series spectrogram, 0.01-0.5 Hz,
    # hrv_spectrograms; night-median normalised, own usable mask, so
    # ecg_gain_norm / ecg_rail_mask do not apply).
    ecg_kind: str = "scalogram"
    # ECG over-time band correlation loss (heart-rate / harmonic / QRS bands):
    # 1 - Pearson over time between predicted and true band power, on windows
    # with >= ecg_corr_min_epochs supervised ECG epochs. 0 = off.
    ecg_corr_loss_weight: float = 0.0
    ecg_corr_t_threshold: float = 0.0
    ecg_corr_min_epochs: int = 32
    exclusive_modality_training: bool = False
    # P(target = ECG) for windows that have both (no-ECG windows target EEG).
    ecg_target_prob: float = 0.5
    # ECG epochs with more than ecg_rail_frac of their bins on the
    # [-40, 20] dB rails (flat or missing lead) are not supervised. Unlike the
    # EEG rail mask this applies to validation too: there is no earlier ECG
    # metric to stay comparable with, and a flat lead has no ECG to score.
    ecg_rail_mask: bool = True
    ecg_rail_frac: float = 0.5

    # ------------------------------------------------------------ perceptual
    # LPIPS on the x-prediction. FRESCO uses 0.1; b2b's own VQGAN tokenizer used
    # perceptual_weight 1.0 on these spectrograms. 0.0 disables it entirely.
    lpips_weight: float = 0.0
    lpips_net: str = "vgg"
    # Square resolution fed to LPIPS; 0 keeps the native 256 x crop_len (more
    # faithful in time but much heavier in activation memory).
    lpips_resolution: int = 256
    # "image": whole-image LPIPS at lpips_resolution. "bands": EEG LPIPS per
    # TRAIN_BANDS band on equal-height crops (lpips_band_height rows, full time
    # resolution), combined with lpips_band_weights (5 values, delta..beta;
    # empty = equal). The ECG/HRV channel always uses the whole image.
    lpips_mode: str = "image"
    lpips_band_height: int = 64
    lpips_band_weights: tuple = ()
    # Apply LPIPS only where t >= threshold. At high noise the conditional mean
    # is legitimately blurry, so penalising it there fights the objective.
    percept_t_threshold: float = 0.0
    # Band-power correlation loss on the x-prediction: 1 - mean over the five
    # bands of the per-window Pearson correlation of mean-dB band power over time.
    # Only tractable because the model predicts the spectrogram directly; a token
    # model would have to decode through its tokenizer to reach band power.
    # Complements the MSE rather than replacing it -- correlation is scale- and
    # shift-invariant, so it constrains shape, not level.
    corr_loss_weight: float = 0.0
    corr_t_threshold: float = 0.0
    # "log" = mean dB (stable, but a 32-min moving average still scores 0.67 so it
    # barely penalises blur); "linear_norm" = the band's share of total linear
    # power, which is the domain b2b's reported metric uses and where smoothing
    # actually costs ~0.15.
    corr_domain: str = "log"
    # Epoch-to-epoch first-difference loss: attacks over-smoothing directly.
    # Levels are a poor blur detector -- a 4-minute average correlates 0.83 on
    # levels and 0.065 on differences, with 6x too little variation.
    tdiff_loss_weight: float = 0.0
    # Apply the first-difference loss only where t >= threshold, for the same
    # reason LPIPS is gated. sharp-patch256 ran it ungated (it borrowed
    # corr_t_threshold, which was 0.0): below the gate the model sees near-pure
    # noise, so the TIMING of the true changes is unknowable and the corr half
    # is unsatisfiable, leaving only the magnitude half -- which reduces to
    # "emit variance, anywhere". That is precisely the broadband per-column
    # jitter the run produced. Defaults to LPIPS's 0.1 rather than to 0.
    tdiff_t_threshold: float = 0.1
    # Domain for the first-difference loss, independent of corr_domain so that
    # the correlation term can stay in whatever domain the control run used and
    # the first difference remains the only variable under test.
    tdiff_domain: str = "log"

    # ------------------------------------------------------------ optimizer
    micro_batch_size: int = 8
    grad_accum_steps: int = 6
    num_steps: int = 250_000
    # >0: stop after this many steps but keep num_steps' learning-rate schedule
    # (a truncated run, step-for-step comparable with the full one).
    stop_after_step: int = 0
    warmup_steps: int = 5_000
    learning_rate: float = 1.5e-4
    adam_beta2: float = 0.95
    weight_decay: float = 0.0
    max_grad_norm: float = 0.0
    ema_decay: float = 0.9999
    amp_dtype: str = "bf16"
    compile_model: bool = False
    ddp_find_unused_parameters: bool = False
    debug_timing: bool = False

    # ------------------------------------------------------------- runtime
    auto_resume: bool = True
    resume_from: str | None = None
    reset_rng_on_resume: bool = False
    log_every: int = 100
    ckpt_every: int = 25_000
    resume_ckpt_every: int = 5_000
    save_final_checkpoint: bool = True
    save_keep: int = 3
    save_keep_every: int = 50_000
    # Track the best checkpoint by a validation metric and keep it as
    # checkpoints/checkpoint_best.pt, exempt from save_keep pruning. The metric
    # name is a key of run_validation's output, e.g. "val/ema/l1_all".
    best_metric: str = ""
    best_metric_mode: str = "min"

    # ----------------------------------------------------------- sampling
    sample_every: int = 5_000
    sample_sampling_steps: int = 32
    # Guidance 1.0 for evaluation: breathing is a dense, time-aligned condition,
    # so amplifying (cond - uncond) distorts fidelity metrics rather than helping.
    # Training still drops the condition 10% of the time, so guidance > 1 remains
    # available for offline inference sweeps.
    sample_guidance_scale: float = 1.0
    sample_count: int = 4
    sample_seed: int = 0
    eval_every: int = 5_000
    # 0 = score every validation batch (full pass); >0 caps it for quick probes.
    eval_batches: int = 0
    eval_sampling_steps: int = 32
    eval_guidance_scale: float = 1.0
    eval_seed: int = 0

    # ------------------------------------------------- derived / helpers
    @property
    def eeg_time_bins(self) -> int:
        return self.crop_len

    @property
    def spec_channels(self) -> int:
        """Channels of the generated image: EEG, plus ECG when enabled."""
        return 2 if self.ecg_channel else 1

    @property
    def eeg_grid_freq(self) -> int:
        return self.freq_bins // self.eeg_patch_freq

    @property
    def eeg_grid_time(self) -> int:
        return self.crop_len // self.eeg_patch_time

    @property
    def breath_seq_len(self) -> int:
        return self.crop_len // self.breath_patch_epochs

    @property
    def breath_samples(self) -> int:
        return self.crop_len * self.epoch_seconds * self.breath_fs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def update_from_mapping(self, values: dict[str, Any]) -> "TrainConfig":
        for key, value in values.items():
            if not hasattr(self, key):
                raise KeyError(f"unknown TrainConfig key in config file: {key}")
            setattr(self, key, _expand(value))
        return self

    def update_from_yaml(self, path: str | Path) -> "TrainConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            values = yaml.safe_load(f) or {}
        if not isinstance(values, dict):
            raise TypeError(f"config file must contain a YAML mapping: {path}")
        return self.update_from_mapping(values)

    def resolve(self) -> "TrainConfig":
        if self.attention_impl not in {"einsum", "sdpa"}:
            raise ValueError("attention_impl must be 'einsum' or 'sdpa'")
        # fp16 is deliberately NOT accepted: the training loop has no GradScaler
        # (it follows FRESCO, which only ever runs bf16), and fp16's narrow
        # exponent range underflows gradients to zero without loss scaling --
        # silently, with the loss still looking plausible. Every GPU this runs
        # on supports bf16. Ask for a GradScaler if fp16 is genuinely needed.
        if self.amp_dtype.lower() not in {"bf16", "bfloat16", "fp32", "float32"}:
            raise ValueError(
                f"unsupported amp_dtype: {self.amp_dtype!r}; use 'bf16' or 'fp32' "
                "(fp16 needs loss scaling, which this loop does not implement)"
            )
        if self.freq_bins % self.eeg_patch_freq:
            raise ValueError("freq_bins must be divisible by eeg_patch_freq")
        if self.crop_len % self.eeg_patch_time:
            raise ValueError("crop_len must be divisible by eeg_patch_time")
        if self.crop_len % self.breath_patch_epochs:
            raise ValueError("crop_len must be divisible by breath_patch_epochs")
        if self.hidden_size % 2:
            raise ValueError("hidden_size must be even for the sin-cos embedding")
        if self.head_dim % 4:
            raise ValueError("head_dim must be divisible by 4 for axial RoPE")
        if self.micro_batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("micro_batch_size and grad_accum_steps must be positive")
        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if self.log_every <= 0:
            raise ValueError("log_every must be positive")
        if self.sample_every < 0 or self.eval_every < 0:
            raise ValueError("sample_every and eval_every must be non-negative")
        if self.sample_every > 0 and self.sample_sampling_steps <= 0:
            raise ValueError("sample_sampling_steps must be positive")
        if self.eval_every > 0:
            if self.eval_sampling_steps <= 0:
                raise ValueError("eval_sampling_steps must be positive")
            if self.eval_batches < 0:
                raise ValueError("eval_batches must be non-negative (0 = full pass)")
        if self.split_mode not in {"exclude", "explicit"}:
            raise ValueError("split_mode must be 'exclude' or 'explicit'")
        if self.split_mode == "explicit" and not self.var_split:
            raise ValueError("split_mode 'explicit' requires var_split")
        if self.val_split_part not in {"holdout", "val", "test"}:
            raise ValueError("val_split_part must be 'holdout', 'val' or 'test'")
        if not 0.0 < self.holdout_frac < 1.0:
            raise ValueError("holdout_frac must be in (0, 1)")
        if self.best_metric_mode not in {"min", "max"}:
            raise ValueError("best_metric_mode must be 'min' or 'max'")
        if not 0.0 <= self.cond_drop_rate <= 1.0:
            raise ValueError("cond_drop_rate must be in [0, 1]")
        if not 0.0 <= self.artifact_token_threshold <= 1.0:
            raise ValueError("artifact_token_threshold must be in [0, 1]")
        if not 0.0 <= self.artifact_drop_frac <= 1.0:
            raise ValueError("artifact_drop_frac must be in [0, 1]")
        if self.flat_rel_threshold < 0.0 or self.flat_abs_threshold < 0.0:
            raise ValueError("flat thresholds must be non-negative")
        if not 0.0 <= self.eeg_rail_frac <= 1.0:
            raise ValueError("eeg_rail_frac must be in [0, 1]")
        if self.model_arch not in ("single", "dual_decoder"):
            raise ValueError("model_arch must be 'single' or 'dual_decoder'")
        if self.model_arch == "dual_decoder":
            if not self.ecg_channel:
                raise ValueError("model_arch dual_decoder needs ecg_channel (its second decoder's target)")
            if self.exclusive_modality_training:
                raise ValueError("dual_decoder decoders never see each other's channel; "
                                 "exclusive_modality_training would only halve supervision")
            if self.hrv_decoder_depth < 1:
                raise ValueError("hrv_decoder_depth must be >= 1")
        if not 0.0 <= self.ecg_rail_frac <= 1.0:
            raise ValueError("ecg_rail_frac must be in [0, 1]")
        if self.ecg_kind not in ("scalogram", "hrv"):
            raise ValueError("ecg_kind must be 'scalogram' or 'hrv'")
        if self.ecg_kind == "hrv" and self.ecg_gain_norm:
            raise ValueError("ecg_gain_norm is for scalograms; HRV is night-median normalised")
        if not 0.0 <= self.breath_timebase_tol < self.breath_timebase_max:
            raise ValueError("need 0 <= breath_timebase_tol < breath_timebase_max")
        if not 0.0 <= self.breath_flip_prob <= 1.0:
            raise ValueError("breath_flip_prob must be in [0, 1]")
        if self.resample_by_label_weight and not (self.resample_nsrr_csv or self.resample_hsp_csv):
            raise ValueError("resample_by_label_weight needs resample_nsrr_csv and/or resample_hsp_csv")
        if self.resample_cap < 1.0:
            raise ValueError("resample_cap must be >= 1")
        if self.ecg_corr_loss_weight < 0.0:
            raise ValueError("ecg_corr_loss_weight must be non-negative")
        if not 0.0 <= self.ecg_corr_t_threshold < 1.0:
            raise ValueError("ecg_corr_t_threshold must be in [0, 1)")
        if not 0.0 <= self.ecg_target_prob <= 1.0:
            raise ValueError("ecg_target_prob must be in [0, 1]")
        if self.ecg_lpips_weight is not None and self.ecg_lpips_weight < 0.0:
            raise ValueError("ecg_lpips_weight must be non-negative")
        if self.ecg_loss_weight < 0.0:
            raise ValueError("ecg_loss_weight must be non-negative")
        if self.cond_drop_rate == 0.0 and self.eval_guidance_scale != 1.0:
            # With no condition dropout the null-token branch is never trained
            # by CFG, so guidance interpolates towards an untrained path.
            raise ValueError(
                "cond_drop_rate 0 trains no unconditional branch; "
                "eval_guidance_scale must be 1.0"
            )
        if self.lpips_mode not in ("image", "bands"):
            raise ValueError("lpips_mode must be 'image' or 'bands'")
        if self.lpips_band_weights and len(self.lpips_band_weights) != 5:
            raise ValueError("lpips_band_weights needs 5 values (delta, theta, alpha, sigma, beta)")
        if self.lpips_weight < 0:
            raise ValueError("lpips_weight must be non-negative")
        if self.lpips_weight > 0:
            if self.lpips_net not in {"vgg", "alex", "squeeze"}:
                raise ValueError("lpips_net must be one of: vgg, alex, squeeze")
            if self.lpips_resolution < 0:
                raise ValueError("lpips_resolution must be non-negative (0 = native)")
        if not 0.0 <= self.percept_t_threshold < 1.0:
            raise ValueError("percept_t_threshold must be in [0, 1)")
        if self.corr_loss_weight < 0:
            raise ValueError("corr_loss_weight must be non-negative")
        if not 0.0 <= self.corr_t_threshold < 1.0:
            raise ValueError("corr_t_threshold must be in [0, 1)")
        if self.corr_domain not in {"log", "linear_norm"}:
            raise ValueError("corr_domain must be 'log' or 'linear_norm'")
        if self.tdiff_loss_weight < 0:
            raise ValueError("tdiff_loss_weight must be non-negative")
        if not 0.0 <= self.tdiff_t_threshold < 1.0:
            raise ValueError("tdiff_t_threshold must be in [0, 1)")
        if self.tdiff_domain not in {"log", "linear_norm"}:
            raise ValueError("tdiff_domain must be 'log' or 'linear_norm'")
        unknown = [
            name
            for name in self.held_out_datasets
            if name.removesuffix("_new") not in DATASET_CHANNELS
        ]
        if unknown:
            raise ValueError(f"unknown held_out_datasets entries: {unknown}")
        self.output_dir = str(Path(self.output_dir).expanduser())
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        return self


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value
