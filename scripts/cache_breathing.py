"""Precompute the preprocessed breathing trace for every recording.

``detect_motion_iterative`` is ~86% of the per-window CPU cost and returns an
identical result on every one of a recording's ~800 visits. This writes it once.

The cached array is the *sleep-trimmed* preprocessed signal, and the trim index
is stored with it: the motion normaliser is global over the trimmed signal, so a
different trim would give a different answer and must invalidate the entry.

The recording list is built once in the parent process -- workers receive plain
paths, so caching does not fire a directory listing per worker.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets
from b2b_jit.datasets.aligned import load_preprocessed_breath


def _last_sleep_epoch(stage_path: Path, eeg_path: Path) -> int:
    try:
        with np.load(stage_path) as handle:
            fs = handle["fs"]
            stage = handle["data"][::30] if fs == 1 else handle["data"]
    except Exception:
        stage = np.zeros(0)
    if stage.size == 0:
        # Missing OR empty hypnogram: no trim, as the loader's _load_stage
        # does (388 I0006 stage files are empty; see BUGS_TO_FIX.md #0f).
        with np.load(eeg_path) as handle:
            return int(handle["data"].shape[1]) - 1
    try:
        return int(np.where((stage > 0) & (stage <= 5))[0][-1])
    except IndexError:
        return len(stage) - 1


def build_one(job: tuple) -> tuple[str, int]:
    (breath_path, stage_path, eeg_path, cache_path, breath_fs, epoch_seconds,
     overwrite, timebase_fix, timebase_tol, timebase_max) = job
    cache_path = Path(cache_path)
    if cache_path.is_file() and not overwrite:
        return ("skipped", 0)
    try:
        last_sleep = _last_sleep_epoch(Path(stage_path), Path(eeg_path))
        with np.load(eeg_path) as handle:
            eeg_epochs = int(handle["data"].shape[1])
        # Exactly the loader's computation, time-base correction included.
        data, motion, scale = load_preprocessed_breath(
            breath_path, last_sleep, eeg_epochs, breath_fs, epoch_seconds,
            timebase_fix, timebase_tol, timebase_max,
        )
        data = data.astype(np.float32)
        # The motion mask ships with the cache. Without it, a cached recording
        # would read as artefact-free and breathing-artefact masking would
        # silently do nothing for exactly the recordings that were cached.
        motion = np.packbits(motion)
    except Exception as exc:  # noqa: BLE001 - report and continue
        return (f"failed {Path(breath_path).name}: {exc}", 0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # The temp name must END in .npz: np.savez appends ".npz" to any path that
    # does not, so a "<uid>.npz.tmp" target silently becomes "<uid>.npz.tmp.npz"
    # and the rename below fails.
    tmp = cache_path.with_name(f"{cache_path.stem}.tmp.npz")
    np.savez(
        tmp, data=data, motion=motion, last_sleep=np.int64(last_sleep),
        motion_bits=np.int64(len(data)),
        # 0.0 = no time-base correction applied; see _load_cached_breath
        timebase_scale=np.float64(0.0 if scale is None else scale),
    )
    tmp.replace(cache_path)
    return ("written", data.nbytes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=mp.cpu_count())
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", choices=("all", "train", "val"), default="all",
                        help="cache only the training or only the validation recordings")
    parser.add_argument("--cache-dir", default=None,
                        help="override the config's breath_cache_dir")
    args = parser.parse_args()

    cfg = TrainConfig().update_from_yaml(args.config)
    cfg.resolve()
    if args.cache_dir:
        cfg.breath_cache_dir = args.cache_dir
    if not cfg.breath_cache_dir:
        raise SystemExit("set breath_cache_dir in the config before caching")

    train, validation = build_datasets(cfg)
    datasets = {
        "all": list(train.datasets) + [validation],
        "train": list(train.datasets),
        "val": [validation],
    }[args.only]
    jobs, seen = [], set()
    for dataset in datasets:
        channel = dataset.breathing_channel
        for recording in dataset.recordings:
            breath_path = recording.breath_path(channel)
            key = breath_path.parent.name + ("_v2" if recording.is_v2(breath_path) else "")
            path = dataset.cache_path(recording, key)
            if path in seen:
                continue
            seen.add(path)
            jobs.append(
                (
                    str(breath_path),
                    str(recording.stage_path),
                    str(recording.eeg_path),
                    str(path),
                    cfg.breath_fs,
                    cfg.epoch_seconds,
                    args.overwrite,
                    cfg.breath_timebase_fix,
                    cfg.breath_timebase_tol,
                    cfg.breath_timebase_max,
                )
            )
    if args.limit:
        jobs = jobs[: args.limit]
    print(
        f"caching {len(jobs)} unique recordings ({len(train)} train + "
        f"{len(validation)} val windows) into {cfg.breath_cache_dir} "
        f"with {args.workers} workers",
        flush=True,
    )

    start = time.time()
    written = skipped = failed = 0
    total = 0
    with mp.Pool(args.workers) as pool:
        for index, (status, nbytes) in enumerate(
            pool.imap_unordered(build_one, jobs, chunksize=8), start=1
        ):
            if status == "written":
                written += 1
                total += nbytes
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
                if failed <= 10:
                    print(f"  {status}", flush=True)
            if index % 2000 == 0:
                rate = index / (time.time() - start)
                print(
                    f"  {index}/{len(jobs)} ({rate:.0f}/s, eta "
                    f"{(len(jobs)-index)/max(rate,1e-9)/60:.1f} min)",
                    flush=True,
                )
    print(
        f"done in {(time.time()-start)/60:.1f} min: written={written} "
        f"skipped={skipped} failed={failed} size={total/1e9:.1f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
