"""Does the model generate the right amount of EEG texture, per band?

For N validation windows, generate EEG with the checkpoint (EMA) at --steps
(32 = the training previews' sampler; 1 = the validation posterior mean) and
compare, per band, generated vs true:
  roughness  mean |x[f, t+1] - x[f, t]| over the band's rows (epoch-to-epoch texture)
  hp_power   mean squared residual after a 9-epoch temporal moving average
Reported as generated / true (1.0 = right amount of texture; < 1 = too smooth).
Same windows, same noise for every checkpoint.

Usage: PYTHONPATH=$PWD python scripts/data_audit/texture_check.py LABEL=CKPT [LABEL=CKPT ...] [--windows N] [--steps S]
"""
import argparse
import random

import torch
import torch.nn.functional as F

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets, collate, spectrogram_target
from b2b_jit.online_eval import BANDS, band_slice, fixed_noise, generate
from b2b_jit.train import _load_model_state, build_model


def texture(x, rows):
    b = x[:, 0, rows].float()                                   # [B, f, T]
    rough = (b[..., 1:] - b[..., :-1]).abs().mean(dim=(1, 2))
    smooth = F.avg_pool1d(F.pad(b.reshape(-1, 1, b.shape[-1]), (4, 4), mode="replicate"), 9, 1)
    hp = (b.reshape(-1, 1, b.shape[-1]) - smooth).pow(2).reshape(b.shape).mean(dim=(1, 2))
    return rough, hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="LABEL=CKPT")
    ap.add_argument("--windows", type=int, default=96)
    ap.add_argument("--steps", type=int, nargs="+", default=[32, 1])
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items, ref = None, None
    for spec in a.ckpts:
        label, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = TrainConfig(); cfg.update_from_mapping(ck["config"]); cfg.compile_model = False
        cfg = cfg.resolve()
        if items is None:   # same windows for every checkpoint
            _, val = build_datasets(cfg)
            random.seed(0)
            pool = [i for i in range(len(val))]
            items = [val[i] for i in random.sample(pool, a.windows)]
        model = build_model(cfg); _load_model_state(model, ck["ema"]); model.to(device).eval()
        for steps in a.steps:
            sums = {n: [0.0, 0.0, 0.0, 0.0] for n in BANDS}   # gen rough, true rough, gen hp, true hp
            for s in range(0, len(items), a.batch):
                batch = collate(items[s:s + a.batch])
                spec_t, mask = spectrogram_target(batch, device, cfg.crop_len)
                bm = batch["breath_mask"].to(device) if (cfg.breath_artifact_mask or cfg.breath_flat_mask) else None
                noise = fixed_noise(cfg, spec_t.shape[0], 1234 + s, device, torch.float32)
                with torch.no_grad():
                    gen = generate(cfg, model, batch["breath"].to(device), steps, 1.0, noise, breath_mask=bm)
                full = mask[:, 0, 0].min(dim=-1).values > 0            # windows with no masked epoch
                for n in BANDS:
                    rows = band_slice(n, gen.shape[-2])
                    gr, gh = texture(gen[:, :1], rows); tr, th = texture(spec_t[:, :1], rows)
                    for k, v in enumerate((gr, tr, gh, th)):
                        sums[n][k] += float(v[full].sum())
            print(f"== {label} (step {ck['step']}, EEG LPIPS {cfg.lpips_weight} {cfg.lpips_mode}), {steps}-step sampler: generated / true")
            print("   " + "  ".join(f"{n}: rough {v[0] / v[1]:.2f} hp {v[2] / v[3]:.2f}" for n, v in sums.items()), flush=True)


if __name__ == "__main__":
    main()
