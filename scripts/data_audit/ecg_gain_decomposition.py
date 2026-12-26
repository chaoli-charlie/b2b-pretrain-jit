"""Where does ECG scalogram variation come from? (normalised model units)

Nested split of pixel variance around the population's average frequency
profile mu_f, flat-lead epochs excluded:
  1 cohort scalar offset        (removed by per-dataset alignment AND per-recording gain)
  2 cohort frequency shape      (removed by neither)
  3 recording scalar offset     (removed by per-recording gain only)
  4 recording frequency shape   (removed by neither)
  5 within-night changes        (what breathing could explain)

Usage: python scripts/data_audit/ecg_gain_decomposition.py [recordings_per_cohort]
"""
import random
import sys

import numpy as np

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets
from b2b_jit.datasets.signal import ECG_DB_MAX, ECG_DB_MIN, normalize_ecg_scalogram


def load(path):
    with np.load(path) as h:
        raw = h["data"].astype(np.float32)
    flat = ((raw <= ECG_DB_MIN) | (raw >= ECG_DB_MAX)).mean(0) > 0.5
    x = normalize_ecg_scalogram(raw)[:, ~flat]
    return x if x.shape[1] >= 60 else None


def main(n=40):
    cfg = TrainConfig().update_from_yaml("configs/pretrain_trainsub_oodeval_ecg_b2bmatch_bs512_excl.yaml").resolve()
    train, val = build_datasets(cfg)
    by_cohort = {}
    for ds in list(train.datasets) + [val]:
        for r in ds.recordings:
            if r.ecg_path is not None:
                by_cohort.setdefault(r.dataset, []).append(r.ecg_path)
    random.seed(0)
    data = {}
    for cohort, paths in sorted(by_cohort.items()):
        xs = [x for x in (load(p) for p in random.sample(paths, min(n, len(paths)))) if x is not None]
        if len(xs) >= 5:
            data[cohort] = xs
    # population average profile, weighting recordings equally
    rec_profiles = {c: [x.mean(1) for x in xs] for c, xs in data.items()}
    mu = np.mean([p for ps in rec_profiles.values() for p in ps], axis=0)  # [F]
    parts = np.zeros(5)
    per_cohort = {}
    for c, xs in data.items():
        prof = np.array(rec_profiles[c]) - mu                          # [R, F] recording profile anomalies
        cohort_prof = prof.mean(0)                                     # [F]
        c_scalar = cohort_prof.mean()
        c_shape = cohort_prof - c_scalar
        r_scalar = prof.mean(1) - c_scalar                             # [R]
        r_shape = prof - cohort_prof[None] - r_scalar[:, None]         # [R, F]
        within = np.mean([x.var(1).mean() for x in xs])
        p = np.array([c_scalar ** 2, (c_shape ** 2).mean(), (r_scalar ** 2).mean(), (r_shape ** 2).mean(), within])
        per_cohort[c] = (len(xs), p)
        parts += p * len(xs)
    parts /= sum(k for k, _ in per_cohort.values())
    names = ["cohort scalar offset", "cohort frequency shape", "recording scalar offset", "recording frequency shape", "within-night changes"]
    tot = parts.sum()
    print(f"ECG variance around the population profile, {sum(k for k, _ in per_cohort.values())} recordings, {len(data)} cohorts (total {tot:.4f}):")
    for name, v in zip(names, parts):
        print(f"  {name:28s} {v:.4f}  {v / tot:6.1%}")
    print(f"  -> removed by per-DATASET alignment: {parts[0] / tot:.1%}; by per-RECORDING gain: {(parts[0] + parts[2]) / tot:.1%}; left for breathing to explain: {parts[4] / tot:.1%}")
    print("\nper cohort (shares): n | cohort-scalar | cohort-shape | rec-scalar | rec-shape | within")
    for c, (k, p) in per_cohort.items():
        s = p / p.sum()
        print(f"  {c:8s} {k:3d} | " + " | ".join(f"{v:6.1%}" for v in s))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
