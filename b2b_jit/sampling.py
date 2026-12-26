"""Euler flow-matching sampler, transplanted from ``fresco/sampling.py``."""

from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def euler_sample(
    model: nn.Module,
    breath: torch.Tensor,
    freq_bins: int,
    time_bins: int,
    steps: int = 32,
    guidance_scale: float = 1.0,
    noise_scale: float = 2.0,
    initial_noise: torch.Tensor | None = None,
    breath_mask: torch.Tensor | None = None,
    autocast_dtype: torch.dtype | None = None,
    channels: int = 1,
    hold_channels: tuple[int, ...] = (),
) -> torch.Tensor:
    """Generate EEG spectrograms conditioned on breathing.

    Guidance interpolates between the null-token (unconditional) and
    breathing-conditioned x-predictions, exactly as FRESCO does with a zeroed
    text attention mask.

    ``hold_channels`` keeps those channels at their initial pure noise for the
    whole solve, as an exclusive-modality model saw the non-target channel in
    training; their returned values are meaningless.
    """
    model.eval()
    batch_size = breath.shape[0]
    device = breath.device
    # The integration state stays fp32; only the model forward is autocast.
    # `autocast_dtype` must be passed explicitly -- inferring it from the inputs
    # silently ran the whole sampler in fp32 (the loader hands over float32),
    # making evaluation ~3x slower than the bf16 training step.
    dtype = torch.float32
    expected = (batch_size, channels, freq_bins, time_bins)
    if initial_noise is None:
        eeg = (
            torch.randn(expected, device=device, dtype=dtype)
            * noise_scale
        )
    else:
        if tuple(initial_noise.shape) != expected:
            raise ValueError(
                f"initial_noise shape {tuple(initial_noise.shape)} != expected {expected}"
            )
        eeg = initial_noise.to(device=device, dtype=dtype)

    cond_mask = torch.ones(batch_size, device=device, dtype=torch.bool)
    null_mask = torch.zeros_like(cond_mask)
    if breath_mask is not None:
        # Sampling must condition on exactly what training conditioned on, or
        # the artefact tokens the model learned to ignore come back at
        # inference as if they were signal.
        cond_mask = cond_mask[:, None] & breath_mask.to(
            device=device, dtype=torch.bool
        )
        null_mask = torch.zeros_like(cond_mask)
    held = eeg[:, list(hold_channels)].clone() if hold_channels else None
    timesteps = torch.linspace(0.0, 1.0, steps + 1, device=device)
    use_autocast = (
        eeg.is_cuda
        and autocast_dtype is not None
        and autocast_dtype in (torch.float16, torch.bfloat16)
    )
    for index in range(steps):
        t0, t1 = timesteps[index], timesteps[index + 1]
        t = torch.full((batch_size,), float(t0), device=device)
        with torch.autocast(
            "cuda",
            dtype=autocast_dtype if use_autocast else torch.float32,
            enabled=use_autocast,
        ):
            if guidance_scale == 1.0:
                prediction = model(eeg, t, breath, cond_mask)
            else:
                conditional = model(eeg, t, breath, cond_mask)
                unconditional = model(eeg, t, breath, null_mask)
                prediction = unconditional + guidance_scale * (
                    conditional - unconditional
                )
        prediction = prediction.float()
        velocity = (prediction - eeg) / (1.0 - t[:, None, None, None]).clamp_min(0.05)
        eeg = eeg + velocity * (t1 - t0)
        if held is not None:
            eeg[:, list(hold_channels)] = held
    return eeg.clamp(-1.0, 1.0)
