"""What does halving the EEG token count cost or save?

Times a full training step at the production geometry for several patch sizes.
Raising the patch size without raising pca_channels would turn the patch
embedding into a 4x rank reduction, so each patch size is measured with a
matching (lossless) pca_channels as well.
"""

from __future__ import annotations

import time

import torch

from b2b_jit.config import TrainConfig
from b2b_jit.diffusion import training_loss
from b2b_jit.train import build_model, build_param_groups, freeze_known_unused_parameters

WARMUP, MEASURE = 4, 10


def bench(label: str, cfg: TrainConfig, device) -> tuple[float, int, int]:
    torch.manual_seed(0)
    model = build_model(cfg).to(device)
    freeze_known_unused_parameters(model)
    params = sum(p.numel() for p in model.parameters())
    tokens = model.grid_freq * model.grid_time
    if cfg.compile_model:
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(
        build_param_groups(model, cfg.weight_decay), lr=1e-4, fused=True
    )
    b = cfg.micro_batch_size
    eeg = torch.randn(b, 1, cfg.freq_bins, cfg.crop_len, device=device).clamp(-1, 1)
    breath = torch.randn(b, 1, cfg.breath_samples, device=device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _, _ = training_loss(
                model, eeg, breath, cond_drop_rate=cfg.cond_drop_rate,
                noise_scale=cfg.noise_scale,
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
    print(f"{label:46s} {per_step*1000:7.1f} ms  {tokens:5d} eeg tok  "
          f"{params/1e6:6.2f} M  peak {peak:5.1f} GB", flush=True)
    del model, optimizer, eeg, breath
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return per_step, tokens, params


def main() -> None:
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    variants = [
        ("(32,8) pca128  current", 32, 8, 128),
        ("(32,8) pca256  lossless embed", 32, 8, 256),
        ("(32,16) pca128 coarser time, LOSSY 4x", 32, 16, 128),
        ("(32,16) pca512 coarser time, lossless", 32, 16, 512),
        ("(64,8) pca512  coarser freq, lossless", 64, 8, 512),
        ("(32,32) pca1024 128 tokens, lossless", 32, 32, 1024),
    ]
    results = {}
    for label, pf, pt, pca in variants:
        cfg = TrainConfig().update_from_yaml("configs/pretrain_all.yaml")
        cfg.update_from_mapping({
            "output_dir": "/tmp/bench_patch", "eeg_patch_freq": pf,
            "eeg_patch_time": pt, "pca_channels": pca,
        })
        cfg.resolve()
        results[label] = bench(label, cfg, device)

    base = results["(32,8) pca128  current"][0]
    print(f"\n{'variant':46s} {'vs current':>11s} {'800-ep ETA':>11s}")
    for label, (value, tokens, params) in results.items():
        print(f"{label:46s} {value/base:10.2f}x {54400*value/3600:10.1f} h")


if __name__ == "__main__":
    main()
