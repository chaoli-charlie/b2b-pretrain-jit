"""Breathing-conditioned EEG spectrogram denoiser.

The architecture mirrors ``fresco/model.py``: a bottleneck patch embedding, a
short single-stream preamble over the conditioning tokens, a stack of
double-stream (joint-attention) blocks with RoPE, and a zero-initialised linear
head that predicts the *clean* sample (x-prediction).

Only the two ends differ from the text-to-image model:

* the "image" is a single-channel EEG multitaper spectrogram, ``[B, 1, F, T]``,
  with F=256 frequency bins and T 30-second epochs, so the patch grid is
  rectangular (F/32 x T/8) instead of square;
* the condition is the raw 1-D breathing signal at 10 Hz, embedded by a strided
  Conv1d exactly like ``BBEncoder`` in b2b-pretrain-charlie, instead of T5 text
  embeddings.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y if self.weight is None else y * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        hidden_dim = math.ceil(hidden_dim / 8) * 8
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.xavier_uniform_(self.w1.weight)
        nn.init.xavier_uniform_(self.w3.weight)
        nn.init.xavier_uniform_(self.w2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def timestep_embedding(
    t: torch.Tensor, dim: int = 256, max_period: int = 10000
) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, device=t.device, dtype=torch.float32)
        / half
    )
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(256, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.normal_(self.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(
            timestep_embedding(t, 256).to(dtype=next(self.parameters()).dtype)
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_1d_rope(x: torch.Tensor, start: int = 0, theta: int = 10000) -> torch.Tensor:
    b, h, n, d = x.shape
    inv = 1.0 / (
        theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    )
    pos = torch.arange(start, start + n, device=x.device, dtype=torch.float32)
    angles = torch.einsum("n,f->nf", pos, inv)
    angles = torch.cat([angles, angles], dim=-1)
    cos = angles.cos()[None, None].to(x.dtype)
    sin = angles.sin()[None, None].to(x.dtype)
    return x * cos + rotate_half(x) * sin


def apply_axial_rope(
    x: torch.Tensor, grid_freq: int, grid_time: int, theta: int = 10000
) -> torch.Tensor:
    """Axial RoPE over a rectangular (frequency, time) patch grid.

    The head dimension is split in half: the first half rotates with the
    frequency index, the second with the time index.  Tokens are ordered
    frequency-major (``index = f * grid_time + t``), matching the flattening of
    the Conv2d patch embedding.
    """
    b, h, n, d = x.shape
    if n != grid_freq * grid_time:
        return apply_1d_rope(x, theta=theta)
    half = d // 2
    x_f, x_t = x[..., :half], x[..., half:]
    freq_index = torch.arange(
        grid_freq, device=x.device, dtype=torch.float32
    ).repeat_interleave(grid_time)
    time_index = torch.arange(grid_time, device=x.device, dtype=torch.float32).repeat(
        grid_freq
    )
    inv = 1.0 / (
        theta ** (torch.arange(0, half, 2, device=x.device, dtype=torch.float32) / half)
    )
    angles_f = torch.einsum("n,f->nf", freq_index, inv)
    angles_t = torch.einsum("n,f->nf", time_index, inv)
    angles_f = torch.cat([angles_f, angles_f], dim=-1)
    angles_t = torch.cat([angles_t, angles_t], dim=-1)
    x_f = x_f * angles_f.cos()[None, None].to(x.dtype) + rotate_half(
        x_f
    ) * angles_f.sin()[None, None].to(x.dtype)
    x_t = x_t * angles_t.cos()[None, None].to(x.dtype) + rotate_half(
        x_t
    ) * angles_t.sin()[None, None].to(x.dtype)
    return torch.cat([x_f, x_t], dim=-1)


def attention_einsum(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, head_dim: int
) -> torch.Tensor:
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * (head_dim**-0.5)
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", weights, v)


def attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    head_dim: int,
    impl: str,
) -> torch.Tensor:
    if impl == "sdpa":
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=False, scale=head_dim**-0.5
        )
    if impl == "einsum":
        return attention_einsum(q, k, v, head_dim)
    raise ValueError(f"unknown attention_impl={impl!r}")


class BottleneckSpectrogramEmbed(nn.Module):
    """Patchify ``[B, 1, F, T]`` into ``[B, (F/pf)*(T/pt), hidden]``."""

    def __init__(
        self,
        patch_freq: int,
        patch_time: int,
        in_channels: int,
        hidden_size: int,
        pca_channels: int,
    ):
        super().__init__()
        self.proj1 = nn.Conv2d(
            in_channels,
            pca_channels,
            kernel_size=(patch_freq, patch_time),
            stride=(patch_freq, patch_time),
            bias=False,
        )
        self.proj2 = nn.Conv2d(pca_channels, hidden_size, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.proj1.weight)
        nn.init.xavier_uniform_(self.proj2.weight)
        nn.init.zeros_(self.proj2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj2(self.proj1(x))
        return x.flatten(2).transpose(1, 2)


class BottleneckBreathEmbed(nn.Module):
    """Patchify the raw 1-D breathing signal into one token per ``patch_samples``.

    Equivalent to ``BBEncoder`` in b2b-pretrain-charlie (a single strided Conv1d),
    with the same pca-style bottleneck the spectrogram embedding uses.
    """

    def __init__(self, patch_samples: int, hidden_size: int, pca_channels: int):
        super().__init__()
        self.patch_samples = patch_samples
        self.proj1 = nn.Conv1d(
            1,
            pca_channels,
            kernel_size=patch_samples,
            stride=patch_samples,
            bias=False,
        )
        self.proj2 = nn.Conv1d(pca_channels, hidden_size, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.proj1.weight)
        nn.init.xavier_uniform_(self.proj2.weight)
        nn.init.zeros_(self.proj2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.proj2(self.proj1(x))
        return x.transpose(1, 2)


class DirectBreathEmbed(nn.Module):
    """One strided Conv1d, ``patch_samples -> hidden``, with no low-rank bottleneck.

    The bottleneck embedding squeezes each 60 s token (600 samples at 10 Hz)
    through ``pca_channels`` (128) linear dimensions, roughly what a signal up
    to ~1 Hz needs, so anything faster (cardiogenic oscillation at the heart
    rate, sharp breath shape) competes for those dimensions. This keeps all of
    it available to the encoder -- exactly b2b-pretrain-charlie's BBEncoder.
    """

    def __init__(self, patch_samples: int, hidden_size: int):
        super().__init__()
        self.patch_samples = patch_samples
        self.proj = nn.Conv1d(1, hidden_size, kernel_size=patch_samples, stride=patch_samples, bias=True)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.proj(x).transpose(1, 2)


def make_breath_embed(patch_samples: int, hidden_size: int, pca_channels: int, bottleneck: bool) -> nn.Module:
    if bottleneck:
        return BottleneckBreathEmbed(patch_samples, hidden_size, pca_channels)
    return DirectBreathEmbed(patch_samples, hidden_size)


def sincos_2d(embed_dim: int, grid_freq: int, grid_time: int) -> torch.Tensor:
    """Frequency-major sin-cos position table for a rectangular patch grid."""
    f, t = torch.meshgrid(
        torch.arange(grid_freq), torch.arange(grid_time), indexing="ij"
    )
    omega = torch.arange(embed_dim // 4, dtype=torch.float32) / (embed_dim // 4)
    omega = 1.0 / (10000**omega)
    out_f = torch.einsum("n,d->nd", f.flatten().float(), omega)
    out_t = torch.einsum("n,d->nd", t.flatten().float(), omega)
    return torch.cat([out_t.sin(), out_t.cos(), out_f.sin(), out_f.cos()], dim=1)


def sincos_1d(embed_dim: int, length: int) -> torch.Tensor:
    omega = torch.arange(embed_dim // 2, dtype=torch.float32) / (embed_dim // 2)
    omega = 1.0 / (10000**omega)
    out = torch.einsum("n,d->nd", torch.arange(length).float(), omega)
    return torch.cat([out.sin(), out.cos()], dim=1)


class PlainBreathBlock(nn.Module):
    """Single-stream self-attention block over breathing tokens."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        mlp_ratio: float,
        qk_norm: bool = True,
        rms_affine: bool = True,
        attention_impl: str = "sdpa",
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        self.attention_impl = attention_impl
        inner = num_heads * head_dim
        self.norm1 = RMSNorm(hidden_size, elementwise_affine=rms_affine)
        self.norm2 = RMSNorm(hidden_size, elementwise_affine=rms_affine)
        self.qkv = nn.Linear(hidden_size, inner * 3)
        self.proj = nn.Linear(inner, hidden_size)
        self.mlp = SwiGLU(hidden_size, int(hidden_size * mlp_ratio))
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, elementwise_affine=rms_affine)
            self.k_norm = RMSNorm(head_dim, elementwise_affine=rms_affine)

    def forward(self, brt: torch.Tensor) -> torch.Tensor:
        b, n, _ = brt.shape
        qkv = self.qkv(self.norm1(brt)).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k, v = [z.transpose(1, 2) for z in (q, k, v)]
        q = apply_1d_rope(q)
        k = apply_1d_rope(k)
        out = attention_forward(q, k, v, self.head_dim, self.attention_impl)
        brt = brt + self.proj(out.transpose(1, 2).reshape(b, n, -1))
        return brt + self.mlp(self.norm2(brt))


class DoubleStreamBlock(nn.Module):
    """Joint attention over concatenated [breathing | EEG] tokens.

    Separate projections and MLPs per modality, one shared attention, axial RoPE
    on the EEG side and 1-D RoPE on the breathing side.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        mlp_ratio: float,
        grid_freq: int,
        grid_time: int,
        qk_norm: bool = True,
        rms_affine: bool = True,
        attention_impl: str = "sdpa",
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.grid_freq = grid_freq
        self.grid_time = grid_time
        self.qk_norm = qk_norm
        self.attention_impl = attention_impl
        inner = num_heads * head_dim
        self.eeg_norm1 = RMSNorm(hidden_size, elementwise_affine=rms_affine)
        self.eeg_norm2 = RMSNorm(hidden_size, elementwise_affine=rms_affine)
        self.br_norm1 = RMSNorm(hidden_size, elementwise_affine=rms_affine)
        self.br_norm2 = RMSNorm(hidden_size, elementwise_affine=rms_affine)
        self.eeg_qkv = nn.Linear(hidden_size, inner * 3)
        self.br_qkv = nn.Linear(hidden_size, inner * 3)
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, elementwise_affine=rms_affine)
            self.k_norm = RMSNorm(head_dim, elementwise_affine=rms_affine)
        self.eeg_proj = nn.Linear(inner, hidden_size)
        self.br_proj = nn.Linear(inner, hidden_size)
        self.eeg_mlp = SwiGLU(hidden_size, int(hidden_size * mlp_ratio))
        self.br_mlp = SwiGLU(hidden_size, int(hidden_size * mlp_ratio))

    def forward(
        self, eeg: torch.Tensor, brt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, le, _ = eeg.shape
        lb = brt.shape[1]
        qe, ke, ve = (
            self.eeg_qkv(self.eeg_norm1(eeg))
            .view(b, le, 3, self.num_heads, self.head_dim)
            .unbind(2)
        )
        qb, kb, vb = (
            self.br_qkv(self.br_norm1(brt))
            .view(b, lb, 3, self.num_heads, self.head_dim)
            .unbind(2)
        )
        q = torch.cat([qb, qe], dim=1).transpose(1, 2)
        k = torch.cat([kb, ke], dim=1).transpose(1, 2)
        v = torch.cat([vb, ve], dim=1).transpose(1, 2)
        if self.qk_norm:
            q_br, q_eeg = self.q_norm(q[:, :, :lb]), self.q_norm(q[:, :, lb:])
            k_br, k_eeg = self.k_norm(k[:, :, :lb]), self.k_norm(k[:, :, lb:])
        else:
            q_br, q_eeg = q[:, :, :lb], q[:, :, lb:]
            k_br, k_eeg = k[:, :, :lb], k[:, :, lb:]
        q = torch.cat(
            [
                apply_1d_rope(q_br),
                apply_axial_rope(q_eeg, self.grid_freq, self.grid_time),
            ],
            dim=2,
        )
        k = torch.cat(
            [
                apply_1d_rope(k_br),
                apply_axial_rope(k_eeg, self.grid_freq, self.grid_time),
            ],
            dim=2,
        )
        out = attention_forward(q, k, v, self.head_dim, self.attention_impl)
        out = out.transpose(1, 2)
        brt = brt + self.br_proj(out[:, :lb].reshape(b, lb, -1))
        eeg = eeg + self.eeg_proj(out[:, lb:].reshape(b, le, -1))
        eeg = eeg + self.eeg_mlp(self.eeg_norm2(eeg))
        brt = brt + self.br_mlp(self.br_norm2(brt))
        return eeg, brt


class Breath2EEGDenoiser(nn.Module):
    def __init__(
        self,
        freq_bins: int = 256,
        time_bins: int = 512,
        patch_freq: int = 32,
        patch_time: int = 8,
        in_channels: int = 1,
        breath_fs: int = 10,
        epoch_seconds: int = 30,
        breath_patch_epochs: int = 2,
        hidden_size: int = 768,
        depth_double: int = 16,
        breath_preamble_depth: int = 2,
        num_heads: int = 12,
        head_dim: int = 64,
        mlp_ratio: float = 2.6667,
        pca_channels: int = 128,
        final_layer_zero: bool = True,
        rms_affine: bool = True,
        qk_norm: bool = True,
        attention_impl: str = "sdpa",
        time_conditioning: bool = True,
        breath_bottleneck: bool = True,
    ):
        super().__init__()
        if freq_bins % patch_freq or time_bins % patch_time:
            raise ValueError("spectrogram size must be divisible by the patch size")
        if time_bins % breath_patch_epochs:
            raise ValueError("time_bins must be divisible by breath_patch_epochs")
        self.freq_bins = freq_bins
        self.time_bins = time_bins
        self.patch_freq = patch_freq
        self.patch_time = patch_time
        self.in_channels = in_channels
        self.grid_freq = freq_bins // patch_freq
        self.grid_time = time_bins // patch_time
        self.breath_patch_samples = breath_patch_epochs * epoch_seconds * breath_fs
        self.breath_seq_len = time_bins // breath_patch_epochs
        self.breath_samples = time_bins * epoch_seconds * breath_fs
        self.time_conditioning = time_conditioning

        self.eeg_embed = BottleneckSpectrogramEmbed(
            patch_freq, patch_time, in_channels, hidden_size, pca_channels
        )
        self.breath_embed = make_breath_embed(
            self.breath_patch_samples, hidden_size, pca_channels, breath_bottleneck
        )
        # Null condition for classifier-free guidance: FRESCO swaps dropped text
        # embeddings for a learned mask token, and this is the same mechanism.
        self.null_breath_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.normal_(self.null_breath_token, std=0.02)
        self.t_embed = TimestepEmbedder(hidden_size)
        self.register_buffer(
            "eeg_pos_embed",
            sincos_2d(hidden_size, self.grid_freq, self.grid_time).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "breath_pos_embed",
            sincos_1d(hidden_size, self.breath_seq_len).unsqueeze(0),
            persistent=False,
        )
        self.breath_blocks = nn.ModuleList(
            [
                PlainBreathBlock(
                    hidden_size,
                    num_heads,
                    head_dim,
                    mlp_ratio,
                    qk_norm=qk_norm,
                    rms_affine=rms_affine,
                    attention_impl=attention_impl,
                )
                for _ in range(breath_preamble_depth)
            ]
        )
        self.blocks = nn.ModuleList(
            [
                DoubleStreamBlock(
                    hidden_size,
                    num_heads,
                    head_dim,
                    mlp_ratio,
                    self.grid_freq,
                    self.grid_time,
                    qk_norm=qk_norm,
                    rms_affine=rms_affine,
                    attention_impl=attention_impl,
                )
                for _ in range(depth_double)
            ]
        )
        self.final_norm = RMSNorm(hidden_size, elementwise_affine=rms_affine)
        self.final = nn.Linear(hidden_size, patch_freq * patch_time * in_channels)
        if final_layer_zero:
            nn.init.zeros_(self.final.weight)
            nn.init.zeros_(self.final.bias)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        pf, pt, c = self.patch_freq, self.patch_time, self.in_channels
        gf, gt = self.grid_freq, self.grid_time
        if n != gf * gt:
            raise ValueError(f"expected {gf * gt} tokens, got {n}")
        x = x.view(b, gf, gt, pf, pt, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.view(b, c, gf * pf, gt * pt)

    def forward(
        self,
        eeg: torch.Tensor,
        t: torch.Tensor,
        breath: torch.Tensor,
        cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the clean EEG spectrogram from a noised one.

        Args:
            eeg: noised spectrogram ``[B, 1, F, T]``.
            t: interpolation position in ``[0, 1]``, ``[B]`` (1 == clean data).
            breath: raw breathing signal ``[B, 1, T * epoch_seconds * fs]``.
            cond_mask: ``[B]`` or ``[B, breath_seq_len]``; False replaces the
                breathing token with the learned null token (CFG / condition
                dropout).
        """
        if breath.shape[-1] != self.breath_samples:
            raise ValueError(
                f"breath length {breath.shape[-1]} != expected {self.breath_samples}"
            )
        eeg_tokens = self.eeg_embed(eeg) + self.eeg_pos_embed.to(
            device=eeg.device, dtype=eeg.dtype
        )
        brt = self.breath_embed(breath.to(dtype=eeg.dtype)) + self.breath_pos_embed.to(
            device=eeg.device, dtype=eeg.dtype
        )
        if cond_mask is not None:
            mask = cond_mask.to(dtype=torch.bool)
            if mask.dim() == 1:
                mask = mask[:, None]
            brt = torch.where(
                mask[..., None], brt, self.null_breath_token.to(dtype=brt.dtype)
            )
        vec = self.t_embed(t).to(dtype=eeg.dtype)
        if self.time_conditioning:
            eeg_tokens = eeg_tokens + vec[:, None]
            brt = brt + vec[:, None]
        for block in self.breath_blocks:
            brt = block(brt)
        for block in self.blocks:
            eeg_tokens, brt = block(eeg_tokens, brt)
        out = self.final(self.final_norm(eeg_tokens))
        return self.unpatchify(out).float()


class ImageDecoder(nn.Module):
    """One modality's decoder: its own patch embedding, timestep embedding,
    double-stream blocks (image tokens attending jointly with a private copy of
    the breathing tokens) and output head. Single-channel."""

    def __init__(
        self,
        freq_bins: int,
        time_bins: int,
        patch_freq: int,
        patch_time: int,
        hidden_size: int,
        depth: int,
        num_heads: int,
        head_dim: int,
        mlp_ratio: float,
        pca_channels: int,
        final_layer_zero: bool = True,
        rms_affine: bool = True,
        qk_norm: bool = True,
        attention_impl: str = "sdpa",
        time_conditioning: bool = True,
    ):
        super().__init__()
        self.patch_freq, self.patch_time = patch_freq, patch_time
        self.grid_freq, self.grid_time = freq_bins // patch_freq, time_bins // patch_time
        self.time_conditioning = time_conditioning
        self.embed = BottleneckSpectrogramEmbed(patch_freq, patch_time, 1, hidden_size, pca_channels)
        self.t_embed = TimestepEmbedder(hidden_size)
        self.register_buffer(
            "pos_embed", sincos_2d(hidden_size, self.grid_freq, self.grid_time).unsqueeze(0),
            persistent=False,
        )
        self.blocks = nn.ModuleList([
            DoubleStreamBlock(hidden_size, num_heads, head_dim, mlp_ratio, self.grid_freq,
                              self.grid_time, qk_norm=qk_norm, rms_affine=rms_affine,
                              attention_impl=attention_impl)
            for _ in range(depth)
        ])
        self.final_norm = RMSNorm(hidden_size, elementwise_affine=rms_affine)
        self.final = nn.Linear(hidden_size, patch_freq * patch_time)
        if final_layer_zero:
            nn.init.zeros_(self.final.weight)
            nn.init.zeros_(self.final.bias)

    def tokens(self, x: torch.Tensor, t: torch.Tensor, brt: torch.Tensor):
        """-> (image tokens, breathing tokens) after the double-stream blocks."""
        tok = self.embed(x) + self.pos_embed.to(device=x.device, dtype=x.dtype)
        if self.time_conditioning:
            vec = self.t_embed(t).to(dtype=x.dtype)
            tok = tok + vec[:, None]
            brt = brt + vec[:, None]
        for block in self.blocks:
            tok, brt = block(tok, brt)
        return tok, brt

    def forward(self, x: torch.Tensor, t: torch.Tensor, brt: torch.Tensor) -> torch.Tensor:
        tok, _ = self.tokens(x, t, brt)
        out = self.final(self.final_norm(tok))
        b = out.shape[0]
        out = out.view(b, self.grid_freq, self.grid_time, self.patch_freq, self.patch_time)
        return out.permute(0, 1, 3, 2, 4).reshape(
            b, 1, self.grid_freq * self.patch_freq, self.grid_time * self.patch_time
        )


class DualDecoderDenoiser(nn.Module):
    """Shared breathing encoder, a separate decoder per target (EEG, HRV).

    * The encoder (breath embedding + ``breath_preamble_depth`` blocks) is the
      ONLY shared part, and it is timestep-free: its output is a function of
      breathing alone (the representation the probes read), and both decoders
      condition on it.
    * Each decoder sees breathing and its own noisy channel, never the other
      modality, so neither target can be read off the other and both can be
      trained on every window (no exclusive-modality halving of supervision).
      Anything the HRV decoder needs that EEG does not must come through the
      encoder; keep it shallow (``hrv_decoder_depth``) so it cannot do that work
      itself.

    Same call signature as :class:`Breath2EEGDenoiser` with ``in_channels=2``:
    ``[B, 2, F, T]`` in, ``[B, 2, F, T]`` out (channel 0 EEG, 1 HRV).
    """

    def __init__(
        self,
        freq_bins: int = 256,
        time_bins: int = 512,
        patch_freq: int = 32,
        patch_time: int = 16,
        breath_fs: int = 10,
        epoch_seconds: int = 30,
        breath_patch_epochs: int = 2,
        hidden_size: int = 768,
        depth_double: int = 8,
        hrv_decoder_depth: int = 4,
        breath_preamble_depth: int = 8,
        num_heads: int = 12,
        head_dim: int = 64,
        mlp_ratio: float = 2.0,
        pca_channels: int = 128,
        final_layer_zero: bool = True,
        rms_affine: bool = True,
        qk_norm: bool = True,
        attention_impl: str = "sdpa",
        time_conditioning: bool = True,
        breath_bottleneck: bool = False,
    ):
        super().__init__()
        if freq_bins % patch_freq or time_bins % patch_time or time_bins % breath_patch_epochs:
            raise ValueError("spectrogram / breathing geometry is not divisible by the patch size")
        self.freq_bins, self.time_bins = freq_bins, time_bins
        self.in_channels = 2
        self.time_conditioning = time_conditioning
        self.breath_patch_samples = breath_patch_epochs * epoch_seconds * breath_fs
        self.breath_seq_len = time_bins // breath_patch_epochs
        self.breath_samples = time_bins * epoch_seconds * breath_fs
        self.breath_embed = make_breath_embed(
            self.breath_patch_samples, hidden_size, pca_channels, breath_bottleneck
        )
        self.null_breath_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.normal_(self.null_breath_token, std=0.02)
        self.register_buffer(
            "breath_pos_embed", sincos_1d(hidden_size, self.breath_seq_len).unsqueeze(0),
            persistent=False,
        )
        self.breath_blocks = nn.ModuleList([
            PlainBreathBlock(hidden_size, num_heads, head_dim, mlp_ratio, qk_norm=qk_norm,
                             rms_affine=rms_affine, attention_impl=attention_impl)
            for _ in range(breath_preamble_depth)
        ])
        common = dict(freq_bins=freq_bins, time_bins=time_bins, patch_freq=patch_freq,
                      patch_time=patch_time, hidden_size=hidden_size, num_heads=num_heads,
                      head_dim=head_dim, mlp_ratio=mlp_ratio, pca_channels=pca_channels,
                      final_layer_zero=final_layer_zero, rms_affine=rms_affine, qk_norm=qk_norm,
                      attention_impl=attention_impl, time_conditioning=time_conditioning)
        self.decoders = nn.ModuleList([
            ImageDecoder(depth=depth_double, **common),
            ImageDecoder(depth=hrv_decoder_depth, **common),
        ])
        # geometry, as Breath2EEGDenoiser exposes it (both decoders share it)
        self.patch_freq, self.patch_time = patch_freq, patch_time
        self.grid_freq, self.grid_time = self.decoders[0].grid_freq, self.decoders[0].grid_time

    def encode_breath(self, breath: torch.Tensor, cond_mask: torch.Tensor | None = None,
                      dtype: torch.dtype | None = None) -> torch.Tensor:
        """Breathing -> encoder tokens ``[B, breath_seq_len, hidden]`` (no timestep)."""
        if breath.shape[-1] != self.breath_samples:
            raise ValueError(f"breath length {breath.shape[-1]} != expected {self.breath_samples}")
        dtype = dtype or breath.dtype
        brt = self.breath_embed(breath.to(dtype=dtype)) + self.breath_pos_embed.to(
            device=breath.device, dtype=dtype)
        if cond_mask is not None:
            mask = cond_mask.to(dtype=torch.bool)
            if mask.dim() == 1:
                mask = mask[:, None]
            brt = torch.where(mask[..., None], brt, self.null_breath_token.to(dtype=brt.dtype))
        for block in self.breath_blocks:
            brt = block(brt)
        return brt

    def forward(self, x: torch.Tensor, t: torch.Tensor, breath: torch.Tensor,
                cond_mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.shape[1] != 2:
            raise ValueError(f"DualDecoderDenoiser expects 2 channels, got {x.shape[1]}")
        brt = self.encode_breath(breath, cond_mask, dtype=x.dtype)
        outs = [dec(x[:, i:i + 1], t, brt) for i, dec in enumerate(self.decoders)]
        return torch.cat(outs, dim=1).float()
