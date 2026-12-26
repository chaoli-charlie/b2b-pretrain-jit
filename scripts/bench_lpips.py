"""Where does the LPIPS overhead go, and what actually removes it?

Times a full training step (forward + backward + optimizer) at the production
geometry for several LPIPS configurations. Measured because the first estimate of
this cost was ~10x too optimistic: VGG runs eagerly outside the compiled model
graph, processes both pred and target, and the antialiased resize is not free.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from b2b_jit.config import TrainConfig
from b2b_jit.diffusion import training_loss
from b2b_jit.perceptual import SpectrogramLPIPS
from b2b_jit.train import build_model, build_param_groups, freeze_known_unused_parameters

WARMUP, MEASURE = 4, 10


class CropLPIPS(SpectrogramLPIPS):
    """Native-resolution random crop instead of an antialiased resize.

    Same pixel count as resizing 256x512 to 256x256, so the same cost, but keeps
    the native frequency/time scale and drops the interpolate entirely.
    """

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(-1.0, 1.0)
        size = self.resolution
        if size > 0 and x.shape[-1] > size:
            start = int(torch.randint(0, x.shape[-1] - size + 1, (1,)).item())
            x = x[..., start : start + size]
        return x.expand(-1, 3, -1, -1)


def bench(label: str, cfg: TrainConfig, device, perceptual, subset: int = 0,
          compile_lpips: bool = False, channels_last: bool = False) -> float:
    torch.manual_seed(0)
    model = build_model(cfg).to(device)
    freeze_known_unused_parameters(model)
    if cfg.compile_model:
        model = torch.compile(model)
    if perceptual is not None:
        perceptual = perceptual.to(device)
        if channels_last:
            perceptual = perceptual.to(memory_format=torch.channels_last)
        if compile_lpips:
            perceptual.model = torch.compile(perceptual.model)
    optimizer = torch.optim.AdamW(
        build_param_groups(model, cfg.weight_decay), lr=1e-4, fused=True
    )
    b = cfg.micro_batch_size
    eeg = torch.randn(b, 1, cfg.freq_bins, cfg.crop_len, device=device).clamp(-1, 1)
    breath = torch.randn(b, 1, cfg.breath_samples, device=device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e, br = (eeg[:subset], breath[:subset]) if subset else (eeg, breath)
            loss, _, _ = training_loss(
                model, eeg, breath, cond_drop_rate=cfg.cond_drop_rate,
                noise_scale=cfg.noise_scale,
                perceptual=perceptual, perceptual_weight=cfg.lpips_weight if perceptual else 0.0,
                percept_t_threshold=cfg.percept_t_threshold,
            )
        loss.backward()
        optimizer.step()

    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(MEASURE):
        step()
    torch.cuda.synchronize()
    per_step = (time.time() - t0) / MEASURE
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"{label:44s} {per_step*1000:8.1f} ms/step   peak {peak:5.1f} GB", flush=True)
    del model, optimizer, eeg, breath
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return per_step


def main() -> None:
    cfg = TrainConfig().update_from_yaml("configs/pretrain_all_lpips.yaml")
    cfg.update_from_mapping({"output_dir": "/tmp/bench_lpips"})
    cfg.resolve()
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)}  micro_batch={cfg.micro_batch_size} "
          f"crop_len={cfg.crop_len} lpips_weight={cfg.lpips_weight}\n")

    baseline = bench("no LPIPS (reference)", cfg, device, None)
    current = bench("vgg 256 resize+antialias (current)", cfg, device,
                    SpectrogramLPIPS("vgg", 256))
    crop = bench("vgg 256 native crop", cfg, device, CropLPIPS("vgg", 256))
    crop_cl = bench("vgg 256 native crop + channels_last", cfg, device,
                    CropLPIPS("vgg", 256), channels_last=True)
    try:
        crop_c = bench("vgg 256 native crop + compiled LPIPS", cfg, device,
                       CropLPIPS("vgg", 256), compile_lpips=True)
    except Exception as exc:
        print(f"compiled LPIPS failed: {type(exc).__name__}: {exc}")
        crop_c = float("nan")
    alex = bench("alex 256 native crop", cfg, device, CropLPIPS("alex", 256))
    small = bench("vgg 128 native crop", cfg, device, CropLPIPS("vgg", 128))

    print(f"\n{'configuration':44s} {'overhead vs no-LPIPS':>22s} {'800-epoch ETA':>14s}")
    for label, value in (
        ("no LPIPS", baseline), ("current (resize 256)", current),
        ("native crop 256", crop), ("crop + channels_last", crop_cl),
        ("crop + compiled LPIPS", crop_c), ("alex crop 256", alex),
        ("vgg crop 128", small),
    ):
        if value != value:  # nan
            continue
        print(f"{label:44s} {100*(value/baseline-1):21.0f}% {cfg.num_steps*value/3600:13.1f} h")


if __name__ == "__main__":
    main()
