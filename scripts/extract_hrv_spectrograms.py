"""HRV spectrograms from the raw ECG: datasets/<cohort>/ecg -> datasets/<cohort>/hrv_spectrograms.

One npz per night, same name as the ECG file, epoch 0 = ECG sample 0 (as the
EEG and ECG scalograms):
  data        float16 [256, epochs]  HR-series PSD (dB, bpm^2/Hz) on `freqs`,
                                     NaN where the 5 min window is <80% clean
  freqs       float32 [256]          0.01 .. 0.5 Hz, log-spaced
  hr_bpm      float32 [epochs]       mean heart rate per epoch (NaN if unusable)
  usable      bool    [epochs]
  rr_coverage float                  fraction of the night on clean R-R
Existing outputs are skipped (resumable); writes are atomic. Never touches the
ecg or ecg_scalograms folders.

Usage: PYTHONPATH=$PWD python scripts/extract_hrv_spectrograms.py COHORT [...]
           [--shard I --num-shards N] [--workers W] [--limit K]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from b2b_jit.hrv import HR_FS, HRV_WINDOW_S, hrv_freqs, hrv_from_ecg

ROOT = Path("/orcd/data/dinaktbi/001/b2b/datasets")
OUT_CHANNEL = "hrv_spectrograms"
FORMAT_VERSION = 1


def process(job):
    src, dst, cohort = job
    if dst.exists():
        return None
    try:
        with np.load(src) as h:
            ecg, fs = h["data"], float(h["fs"])
        epochs = int(len(ecg) // (30 * fs))
        if epochs < 1:
            raise ValueError("shorter than one epoch")
        out = hrv_from_ecg(ecg[: int(epochs * 30 * fs)], fs, epochs)
        tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.npz")
        np.savez(
            tmp, data=out["data"].astype(np.float16), freqs=hrv_freqs().astype(np.float32),
            hr_bpm=out["hr_bpm"], usable=out["usable"], rr_coverage=np.float32(out["rr_coverage"]),
            source_fs=np.float32(fs), hr_fs=np.float32(HR_FS), window_s=np.int32(HRV_WINDOW_S),
            epoch_seconds=np.int32(30), cached_start_epoch=np.int32(0), source_epochs=np.int32(epochs),
            format_version=np.int32(FORMAT_VERSION), dataset=np.array(cohort), uid=np.array(src.stem),
        )
        os.replace(tmp, dst)
        d = out["data"][:, out["usable"]]
        pct = np.percentile(d, [1, 50, 99]).round(1).tolist() if d.size else None
        return dict(uid=src.stem, cohort=cohort, epochs=epochs, usable=float(out["usable"].mean()),
                    rr_coverage=out["rr_coverage"], db_p1_p50_p99=pct,
                    hr_median=float(np.nanmedian(out["hr_bpm"])) if np.isfinite(out["hr_bpm"]).any() else None)
    except Exception as exc:  # keep going; report at the end
        return dict(uid=src.stem, cohort=cohort, error=f"{type(exc).__name__}: {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohorts", nargs="+")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="per cohort, for smoke tests")
    ap.add_argument("--log-dir", default="scripts/output/hrv_extract")
    a = ap.parse_args()
    jobs = []
    for cohort in a.cohorts:
        src_dir, dst_dir = ROOT / cohort / "ecg", ROOT / cohort / OUT_CHANNEL
        if not src_dir.is_dir():
            print(f"{cohort}: no raw ecg folder, skipped", flush=True)
            continue
        dst_dir.mkdir(exist_ok=True)
        for tmp in dst_dir.glob(".*.tmp.npz"):   # stale partial writes from a killed run
            if a.num_shards == 1:
                tmp.unlink()
        names = sorted(p.name for p in src_dir.iterdir() if p.suffix == ".npz")
        names = names[a.shard::a.num_shards]
        if a.limit:
            names = names[: a.limit]
        jobs += [(src_dir / n, dst_dir / n, cohort) for n in names]
    todo = [j for j in jobs if not j[1].exists()]
    print(f"shard {a.shard}/{a.num_shards}: {len(jobs)} nights, {len(todo)} to do", flush=True)
    Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    log = open(Path(a.log_dir) / f"shard{a.shard:03d}_{int(time.time())}.jsonl", "w")
    t0, done, errors = time.time(), 0, 0
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(process, todo, chunksize=4):
            if r is None:
                continue
            log.write(json.dumps(r) + "\n")
            done += 1
            errors += "error" in r
            if done % 500 == 0:
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(todo)}  {rate:.1f} nights/s  errors {errors}", flush=True)
    log.close()
    print(f"done: {done} written, {errors} errors, {time.time() - t0:.0f} s", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
