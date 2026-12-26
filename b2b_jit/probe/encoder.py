"""Frozen b2b-jit encoders for downstream probing.

The b2b probe runs its pretrained transformer on ``[buffer | breathing]`` with
the EEG tokens dropped entirely, then pools.  A diffusion denoiser has no
breathing-only forward pass, so the analogous representation has to be named
explicitly.  Four taps are offered:

``preamble``
    Breathing tokens after the breath-only preamble blocks.  Structurally the
    closest match to b2b's ``_run_encoder`` (breathing-only, no EEG, no
    sampling), but only ``breath_preamble_depth`` blocks deep.

``joint_breath``
    Breathing tokens after the double-stream blocks, with the EEG stream fed
    pure noise at ``t = 0``.  Same inputs the sampler starts from, so nothing
    here requires ground-truth EEG, and the breathing stream has been through
    ``breath_preamble_depth + depth_double`` blocks -- comparable depth to b2b.

``joint_eeg``
    The EEG token stream after the double-stream blocks, same noise-fed inputs.
    What the model has decided to write, one step before the output head.

``spec``
    The generated spectrogram itself, summarised per crop as the per-frequency
    mean and standard deviation over time (2 * freq_bins dims).  This is the
    "treat the generated EEG as the representation" option; it costs a full
    sampling loop per crop.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import TrainConfig
from ..model import Breath2EEGDenoiser, DualDecoderDenoiser
from ..sampling import euler_sample

TAPS = ("preamble", "joint_breath", "joint_eeg", "spec")


class ProbeEncoder(nn.Module):
    """Wraps a denoiser and exposes one representation tap."""

    def __init__(
        self,
        model: Breath2EEGDenoiser,
        cfg: TrainConfig,
        tap: str = "joint_breath",
        tap_t: float = 0.0,
        noise_scale: float | None = None,
        noise_seed: int = 0,
        sampling_steps: int = 32,
        guidance_scale: float = 1.0,
        spec_token_groups: int = 16,
    ) -> None:
        super().__init__()
        if tap not in TAPS:
            raise ValueError(f"unknown tap {tap!r}; choose from {TAPS}")
        self.model = model
        self.cfg = cfg
        self.tap = tap
        self.tap_t = float(tap_t)
        self.noise_scale = float(cfg.noise_scale if noise_scale is None else noise_scale)
        self.noise_seed = int(noise_seed)
        # 0 means "use what this checkpoint was evaluated with" -- for these
        # runs that is 1, where the Euler solve reduces to the x-prediction.
        self.sampling_steps = int(sampling_steps) or int(cfg.eval_sampling_steps)
        self.guidance_scale = float(guidance_scale)
        # Segment the generated spectrogram the same way EEGBagDataset
        # segments the real one, so generated-vs-real is matched on
        # temporal granularity as well as on features.
        self.spec_token_groups = int(spec_token_groups)

    @property
    def embed_dim(self) -> int:
        if self.tap == "spec":
            return 2 * self.cfg.freq_bins
        return self.cfg.hidden_size

    @property
    def tokens_per_crop(self) -> int:
        if self.tap == "spec":
            return self.spec_token_groups
        if self.tap == "joint_eeg":
            return self.cfg.eeg_grid_freq * self.cfg.eeg_grid_time
        return self.cfg.breath_seq_len

    def _noise(self, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """One fixed noise draw, shared by every crop.

        Drawing per-crop noise from a seeded stream would make a crop's
        representation depend on its position in the batch.  Broadcasting a
        single draw makes the representation a deterministic function of the
        breathing signal alone, which is what a probe needs.
        """
        generator = torch.Generator(device="cpu").manual_seed(self.noise_seed)
        shape = (1, self.cfg.spec_channels, self.cfg.freq_bins, self.cfg.crop_len)
        noise = torch.randn(shape, generator=generator) * self.noise_scale
        return noise.to(device=device, dtype=dtype).expand(batch, -1, -1, -1).contiguous()

    def _transformer_tap(
        self, breath: torch.Tensor, breath_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        model = self.model
        batch = breath.shape[0]
        device = breath.device
        dtype = next(model.parameters()).dtype
        if isinstance(model, DualDecoderDenoiser):
            # preamble = the shared, timestep-free encoder; the joint taps run
            # the EEG decoder (decoders[0]) on noise at tap_t, as below.
            brt = model.encode_breath(breath, breath_mask, dtype=dtype)
            if self.tap == "preamble":
                return brt
            dec = model.decoders[0]
            t = torch.full((batch,), self.tap_t, device=device, dtype=torch.float32)
            noise = self._noise(batch, device, dtype)[:, :1]
            tok, brt = dec.tokens(noise, t, brt)
            return tok if self.tap == "joint_eeg" else brt

        brt = model.breath_embed(breath.to(dtype=dtype)) + model.breath_pos_embed.to(
            device=device, dtype=dtype
        )
        if breath_mask is not None:
            # Same substitution the training forward does: an artefact token
            # becomes the learned null token, not a zero and not a gap.
            mask = breath_mask.to(device=device, dtype=torch.bool)
            brt = torch.where(
                mask[..., None], brt, model.null_breath_token.to(dtype=brt.dtype)
            )
        t = torch.full((batch,), self.tap_t, device=device, dtype=torch.float32)
        vec = model.t_embed(t).to(dtype=dtype)
        if model.time_conditioning:
            brt = brt + vec[:, None]
        for block in model.breath_blocks:
            brt = block(brt)
        if self.tap == "preamble":
            return brt

        eeg = self._noise(batch, device, dtype)
        eeg_tokens = model.eeg_embed(eeg) + model.eeg_pos_embed.to(
            device=device, dtype=dtype
        )
        if model.time_conditioning:
            eeg_tokens = eeg_tokens + vec[:, None]
        for block in model.blocks:
            eeg_tokens, brt = block(eeg_tokens, brt)
        return eeg_tokens if self.tap == "joint_eeg" else brt

    def _spec_tap(
        self, breath: torch.Tensor, breath_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        initial = self._noise(breath.shape[0], breath.device, torch.float32)
        spec = euler_sample(
            self.model,
            breath,
            freq_bins=self.cfg.freq_bins,
            time_bins=self.cfg.crop_len,
            steps=self.sampling_steps,
            guidance_scale=self.guidance_scale,
            noise_scale=self.noise_scale,
            initial_noise=initial,
            breath_mask=breath_mask,
            autocast_dtype=None,
            channels=self.cfg.spec_channels,
            # the EEG tap: with exclusive-modality training, ECG stays at noise
            hold_channels=(1,) if self.cfg.exclusive_modality_training and self.cfg.spec_channels > 1 else (),
        )
        # (B, C, F, T) -> (B, groups, 2F) on the EEG channel: per-frequency mean and std within
        # each of `spec_token_groups` consecutive time segments. Identical to
        # what EEGBagDataset computes for the REAL spectrogram, so the only
        # difference between the two taps is generated vs measured.
        flat = spec[:, 0].float()
        batch, freq, time = flat.shape
        groups = self.spec_token_groups
        if time % groups:
            raise ValueError(f"time {time} not divisible by spec_token_groups {groups}")
        windowed = flat.reshape(batch, freq, groups, time // groups)
        return torch.cat(
            [windowed.mean(dim=-1), windowed.std(dim=-1)], dim=1
        ).transpose(1, 2)

    def forward(
        self, breath: torch.Tensor, breath_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``breath``: ``(N, 1, crop_samples)`` -> ``(N, tokens, embed_dim)``."""
        if self.tap == "spec":
            return self._spec_tap(breath, breath_mask)
        return self._transformer_tap(breath, breath_mask)


def load_encoder(
    checkpoint_path: str,
    weights: str = "ema",
    device: torch.device | str = "cuda",
    overrides: dict | None = None,
    **encoder_kwargs,
) -> tuple[ProbeEncoder, TrainConfig, int, list[str]]:
    """Rebuild the pretrained denoiser from a checkpoint and wrap it.

    The training config travels inside the checkpoint, so the probe never has to
    be told the geometry of the run it is probing.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = TrainConfig()
    cfg.update_from_mapping(checkpoint["config"])
    if overrides:
        cfg.update_from_mapping(overrides)
    cfg.resolve()

    if weights not in ("ema", "model"):
        raise ValueError(f"weights must be 'ema' or 'model', got {weights!r}")
    state = checkpoint[weights]
    state = {k[len("module.") :] if k.startswith("module.") else k: v for k, v in state.items()}

    from ..train import build_model   # one constructor for every architecture

    model = build_model(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"checkpoint is missing denoiser weights: {sorted(missing)}")
    encoder = ProbeEncoder(model, cfg, **encoder_kwargs).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder, cfg, int(checkpoint.get("step", 0)), sorted(unexpected)
