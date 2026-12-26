"""Find the largest micro_batch_size that fits, at grad_accum_steps=1.

Runs real forward/backward/optimizer steps of the production model on synthetic
tensors, so the numbers reflect activation memory rather than dataloader luck.
Reports the measured peak per batch size, fits activation cost per sample, and
extrapolates the ceiling for the GPU sizes on this cluster.
"""

from __future__ import annotations

import torch

from b2b_jit.config import TrainConfig
from b2b_jit.diffusion import training_loss
from b2b_jit.train import build_model, freeze_known_unused_parameters

CANDIDATES = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
GPU_CAPACITY_GB = {"L40S": 44.4, "A100-40": 39.5, "A100-80": 79.2, "H100": 79.2, "H200": 139.7}


def main() -> None:
    cfg = TrainConfig().update_from_yaml("configs/pretrain_shhs1.yaml")
    cfg.update_from_mapping({"output_dir": "/tmp/batch_probe", "grad_accum_steps": 1})
    cfg.resolve()
    device = torch.device("cuda", 0)
    name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    torch.backends.cuda.matmul.allow_tf32 = True

    model = build_model(cfg).to(device)
    frozen = freeze_known_unused_parameters(model)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ema = torch.optim.swa_utils.AveragedModel(model) if False else None
    # Mirror train.py: an EMA copy lives on the GPU alongside the model.
    ema_model = build_model(cfg).to(device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4, fused=True
    )
    print(f"GPU: {name}  total={total_gb:.1f} GB")
    print(f"model: {params/1e6:.2f} M params ({trainable/1e6:.2f} M trainable, {len(frozen)} frozen tensors)")
    print(f"geometry: crop_len={cfg.crop_len} eeg_tokens={cfg.eeg_grid_freq*cfg.eeg_grid_time} "
          f"breath_tokens={cfg.breath_seq_len} amp={cfg.amp_dtype}\n")

    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated() / 1e9
    print(f"fixed cost (weights + EMA + optimizer states, pre-step): {baseline:.2f} GB\n")
    print(f"{'batch':>6} {'peak alloc GB':>14} {'peak reserv GB':>15} {'GB/sample':>11}  result")

    results = []
    for batch in CANDIDATES:
        try:
            eeg = torch.randn(batch, 1, cfg.freq_bins, cfg.crop_len, device=device)
            breath = torch.randn(batch, 1, cfg.breath_samples, device=device)
            torch.cuda.reset_peak_memory_stats()
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _, _ = training_loss(
                        model, eeg, breath, cond_drop_rate=cfg.cond_drop_rate,
                        noise_scale=cfg.noise_scale,
                    )
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1e9
            reserved = torch.cuda.max_memory_reserved() / 1e9
            per_sample = (peak - baseline) / batch
            results.append((batch, peak, per_sample))
            print(f"{batch:6d} {peak:14.2f} {reserved:15.2f} {per_sample:11.3f}  OK")
            del eeg, breath, loss
        except torch.cuda.OutOfMemoryError:
            print(f"{batch:6d} {'-':>14} {'-':>15} {'-':>11}  OOM")
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break
        torch.cuda.empty_cache()

    if len(results) >= 2:
        (b1, p1, _), (b2, p2, _) = results[-2], results[-1]
        slope = (p2 - p1) / (b2 - b1)
        intercept = p2 - slope * b2
        print(f"\nfit: peak_GB = {intercept:.2f} + {slope:.4f} x batch   (from batch {b1} and {b2})")
        print(f"largest measured OK batch on this GPU: {results[-1][0]}")
        print("\nextrapolated max batch at 90% of capacity:")
        for gpu, cap in GPU_CAPACITY_GB.items():
            print(f"  {gpu:9s} ({cap:5.1f} GB): {int((0.9*cap - intercept)/slope):4d} "
                  f"-> global batch on 4 GPUs = {4*int((0.9*cap - intercept)/slope)}")
        print("\nNote: DDP adds roughly one gradient-sized reduction buffer per rank")
        print(f"      (~{trainable*4/1e9:.2f} GB), reduced by gradient_as_bucket_view=True.")


if __name__ == "__main__":
    main()
