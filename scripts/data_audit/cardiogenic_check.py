"""Does the breathing input carry the heartbeat (cardiogenic oscillations)?

Per 60 s stretch (one breathing token): strongest breathing-spectrum peak in
0.7-2.5 Hz vs the ECG scalogram's heart-rate ridge in the same band. Agreement
within +-0.08 Hz (~5 bpm) is compared with chance (breathing from another
night). Uses the model's own aligned, preprocessed windows (first 512 epochs).

Usage: python scripts/data_audit/cardiogenic_check.py [nights_per_cohort]
"""
import random
import sys

import numpy as np

from b2b_jit.config import TrainConfig
from b2b_jit.data import build_datasets
from b2b_jit.datasets.signal import ECG_DB_MAX, ECG_DB_MIN

LO, HI, TOL = 0.7, 2.5, 0.08
FS = 10
SEG = 600  # 60 s
NFFT = 4096
F_BR = np.fft.rfftfreq(NFFT, 1 / FS)
BAND_BR = (F_BR >= LO) & (F_BR <= HI)
F_ECG = 0.5 * (40 / 0.5) ** (np.arange(256) / 255)  # scalogram rows, log 0.5-40 Hz
BAND_ECG = (F_ECG >= LO) & (F_ECG <= HI)


def breath_peaks(br):
    segs = br[: len(br) // SEG * SEG].reshape(-1, SEG)
    segs = segs - segs.mean(1, keepdims=True)
    spec = np.abs(np.fft.rfft(segs * np.hanning(SEG), n=NFFT, axis=1)) ** 2
    band = spec[:, BAND_BR]
    peak = F_BR[BAND_BR][band.argmax(1)]
    prominence = band.max(1) / np.median(band, axis=1)
    return peak, prominence


def hr_ridge(ecg, usable):
    # per 60 s = two epochs: average the two columns, argmax in the HR band
    cols = ecg[:, : ecg.shape[1] // 2 * 2].reshape(256, -1, 2).mean(2)
    ok = usable[: usable.size // 2 * 2].reshape(-1, 2).all(1)
    return F_ECG[BAND_ECG][cols[BAND_ECG].argmax(0)], ok


def main(n=40):
    cfg = TrainConfig().update_from_yaml("configs/pretrain_trainsub_oodeval_ecg_b2bmatch_bs512_excl.yaml").resolve()
    train, val = build_datasets(cfg)
    by_cohort = {}
    for ds in list(train.datasets) + [val]:
        ds.train = False  # deterministic crop at epoch 0, no flip
        for i, r in enumerate(ds.recordings):
            if r.ecg_path is not None:
                by_cohort.setdefault(r.dataset, []).append((ds, i))
    random.seed(0)
    want = ["I0004", "S0001", "I0003", "I0006", "I0002", "mros1", "mesa", "shhs1", "shhs2", "wsc", "cfs", "sof"]
    print(f"{'cohort':7s} {'nights':>6s} {'match':>7s} {'chance':>7s} {'match | prominent peak':>23s} {'share prominent':>16s}")
    for cohort in want:
        items = random.sample(by_cohort.get(cohort, []), min(n, len(by_cohort.get(cohort, []))))
        rows = []
        for ds, i in items:
            it = ds[i]
            if int(it["valid_epochs"]) < 100 or not it["ecg_mask"].any():
                continue
            peak, prom = breath_peaks(it["breath"][0])
            hr, ok = hr_ridge(it["ecg"][0], it["ecg_mask"])
            k = min(len(peak), len(hr))
            rows.append((peak[:k], prom[:k], hr[:k], ok[:k]))
        if len(rows) < 2:
            print(f"{cohort:7s} {len(rows):6d}   (too few)"); continue
        match = np.concatenate([np.abs(p - h)[o] <= TOL for p, _, h, o in rows])
        prom = np.concatenate([pr[o] for _, pr, _, o in rows])
        # chance: pair each night's HR with the NEXT night's breathing
        chance = []
        for (p1, _, _, _), (_, _, h2, o2) in zip(rows[1:] + rows[:1], rows):
            k = min(len(p1), len(h2))
            chance.append(np.abs(p1[:k] - h2[:k])[o2[:k]] <= TOL)
        chance = np.concatenate(chance)
        strong = prom >= 10
        print(f"{cohort:7s} {len(rows):6d} {match.mean():7.1%} {chance.mean():7.1%} {match[strong].mean() if strong.any() else float('nan'):23.1%} {strong.mean():16.1%}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
