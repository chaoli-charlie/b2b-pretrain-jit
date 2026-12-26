"""Measure what torch.compile is worth at the production geometry.

Times eager vs compiled forward+backward+optimizer steps on one GPU using the
real model and synthetic tensors, so the loader is out of the picture and the
number is purely the compute step that dominates training (0.78 s of a measured
1.04 s step on 4x L40S).
"""

from __future__ import annotations

import time

import torch

from b2b_jit.config import TrainConfig
from b2b_jit.diffusion import training_loss
from b2b_jit.train import build_model, build_param_groups, freeze_known_unused_parameters

WARMUP, MEASURE = 5, 15


def bench(label: str, cfg: TrainConfig, device: torch.device, compile_model: bool) -> float:
    torch.manual_seed(0)
    model = build_model(cfg).to(device)
    freeze_known_unused_parameters(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if compile_model:
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(
        build_param_groups(model, cfg.weight_decay), lr=cfg.learning_rate, fused=True
    )
    eeg = torch.randn(cfg.micro_batch_size, 1, cfg.freq_bins, cfg.crop_len, device=device)
    breath = torch.randn(cfg.micro_batch_size, 1, cfg.breath_samples, device=device)

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _, _ = training_loss(
                model, eeg, breath, cond_drop_rate=cfg.cond_drop_rate,
                noise_scale=cfg.noise_scale,
            )
        loss.backward()
        optimizer.step()

    t0 = time.time()
    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    warmup_s = time.time() - t0

    t0 = time.time()
    for _ in range(MEASURE):
        step()
    torch.cuda.synchronize()
    per_step = (time.time() - t0) / MEASURE

    tokens = cfg.micro_batch_size * (
        cfg.eeg_grid_freq * cfg.eeg_grid_time + cfg.breath_seq_len
    )
    tflops = 6 * trainable * tokens / per_step / 1e12
    peak = {"L40S": 362.0, "H100": 989.0, "H200": 989.0, "A100": 312.0}
    name = torch.cuda.get_device_name(0)
    cap = next((v for k, v in peak.items() if k in name.upper()), None)
    mfu = f"{100*tflops/cap:.1f}%" if cap else "n/a"
    print(f"{label:22s} {per_step*1000:8.1f} ms/step  {tflops:6.1f} TFLOPS  MFU {mfu:>6}  "
          f"(warmup {warmup_s:.1f} s)")
    del model, optimizer, eeg, breath
    torch.cuda.empty_cache()
    return per_step


def main() -> None:
    cfg = TrainConfig().update_from_yaml("configs/pretrain_all.yaml")
    cfg.update_from_mapping({"output_dir": "/tmp/bench_compile"})
    cfg.resolve()
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"micro_batch={cfg.micro_batch_size} crop_len={cfg.crop_len} "
          f"depth={cfg.depth_double} hidden={cfg.hidden_size}\n")

    eager = bench("eager", cfg, device, compile_model=False)
    compiled = bench("torch.compile", cfg, device, compile_model=True)
    print(f"\nspeedup: {eager/compiled:.2f}x")
    steps = cfg.num_steps
    print(f"{steps} steps (800 epochs), 4 ranks:")
    print(f"  eager        {steps*eager/3600:5.1f} h")
    print(f"  compiled     {steps*compiled/3600:5.1f} h")
    print("(step time here excludes dataloading; measured data_s was ~0-0.33 s "
          "and mostly hidden by prefetch)")


if __name__ == "__main__":
    main()
