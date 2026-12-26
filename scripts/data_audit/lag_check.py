"""Lagged cross-correlation of epoch-level arousal markers across modalities.

B: log per-epoch std of raw breathing (movement / arousal bursts)
E: EEG mean dB over 16-32 Hz (arousal / movement)
C: ECG scalogram mean dB over 10-40 Hz (movement; broadband)
corr(X[t], Y[t + lag]); a peak at lag L > 0 means Y's events come L epochs after X's.
If two modalities are time-aligned, their correlation peaks at lag 0.

Usage: python scripts/data_audit/lag_check.py   (8 nights per dataset)
"""
import os
import random

import numpy as np

ROOT = "/orcd/data/dinaktbi/001/b2b/datasets"
LAGS = range(-10, 11)
DATASETS = ["shhs1_new", "mesa_new", "chat1_new", "wsc_new", "mros2_new",
            "I0002", "I0003", "I0004", "I0006", "S0001"]


def z(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-9)


def xcorr(a, b):
    a, b = z(a), z(b)
    out = []
    for lag in LAGS:
        if lag >= 0:
            x, y = a[: len(a) - lag], b[lag:]
        else:
            x, y = a[-lag:], b[: len(b) + lag]
        ok = np.isfinite(x) & np.isfinite(y)
        out.append(np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 50 else np.nan)
    return np.array(out)


def series(d, n):
    with np.load(f"{ROOT}/{d}/abdominal/{n}") as h:
        br, fs = h["data"].astype(np.float64), float(h["fs"])
    spe = int(round(fs * 30))
    with np.load(f"{ROOT}/{d}/c4_m1_multitaper/{n}") as h:
        eeg = h["data"]
    T = min(eeg.shape[1], len(br) // spe)
    B = np.log(br[: T * spe].reshape(T, spe).std(axis=1) + 1e-6)
    E = eeg[128:256, :T].mean(axis=0)  # 8 bins / Hz -> 16-32 Hz
    C = np.full(T, np.nan)
    with np.load(f"{ROOT}/{d}/ecg_scalograms/{n}") as h:
        ecg, freqs = h["data"].astype(np.float32), h["freqs"]
        start = int(h["cached_start_epoch"]) if "cached_start_epoch" in h.files else 0
    c = ecg[freqs >= 10].mean(axis=0)
    lo, hi = max(start, 0), min(start + ecg.shape[1], T)
    C[lo:hi] = c[lo - start : hi - start]
    return B, E, C, eeg.shape[1], len(br) / spe, ecg.shape[1]


def peak(c):
    i = int(np.nanargmax(c))
    return list(LAGS)[i], c[i], c[list(LAGS).index(0)]


def main():
    random.seed(0)
    for d in DATASETS:
        names = sorted(
            set(os.listdir(f"{ROOT}/{d}/ecg_scalograms"))
            & set(os.listdir(f"{ROOT}/{d}/c4_m1_multitaper"))
            & set(os.listdir(f"{ROOT}/{d}/abdominal"))
        )
        random.shuffle(names)
        print(f"== {d}   per night: lag(peak r / r@0)   B->E | E->C | B->C   [eeg T, breath T, ecg T]")
        for n in names[:8]:
            B, E, C, Te, Tb, Tc = series(d, n)
            cells = []
            for a, b in ((B, E), (E, C), (B, C)):
                L, rp, r0 = peak(xcorr(a, b))
                cells.append(f"{L:+3d}({rp:.2f}/{r0:.2f})")
            print(f"   {n[:28]:28s} " + " | ".join(cells) + f"   [{Te}, {Tb:.1f}, {Tc}]")


if __name__ == "__main__":
    main()
