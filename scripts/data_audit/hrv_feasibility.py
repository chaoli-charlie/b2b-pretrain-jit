"""Is HRV more predictable from breathing than the ECG scalogram?

For validation nights with raw ECG (datasets/<cohort>_new/ecg), per 30 s epoch:
  targets  ECG scalogram band power (hr / harm / qrs, the training target),
           HRV from R-peaks (mean HR, log LF 0.04-0.15 Hz, log HF 0.15-0.4 Hz
           of the 4 Hz HR series in a centred 5 min window, log RMSSD), and
           EEG delta / sigma as the reference for "predictable from breathing".
  features hand-made breathing features (log spectrum of a centred 5 min and
           1 min window, epoch log-variance, motion fraction), lags -3..+3.

The SAME ridge predictor is fit for every target on half the nights and tested
on the rest, so targets are compared on equal terms:
  over-time   features and targets z-scored per night; Pearson per 512-epoch
              window (as validation), mean over windows. Compare with shuffled
              pairing (features from another test night).
  night level night-mean features -> night-mean target minus its cohort mean,
              leave-one-out ridge over all nights; Pearson r.

Usage: PYTHONPATH=$PWD python scripts/data_audit/hrv_feasibility.py CONFIG [--per-cohort N]
"""
import argparse
import random
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import interp1d

from b2b_jit.config import TrainConfig
from b2b_jit.hrv import clean_rr, r_peaks
from b2b_jit.data import build_datasets
from b2b_jit.datasets.signal import normalize_eeg_spectrogram
from b2b_jit.online_eval import band_slice
from b2b_jit.perceptual import ECG_BANDS, ecg_band_rows

HR_FS = 4.0
WIN_EPOCHS = 512
LAGS = range(-3, 4)
TARGETS = ["sc_hr", "sc_harm", "sc_qrs", "hr_mean", "log_lf", "log_hf", "log_rmssd", "eeg_delta", "eeg_sigma"]
DS = None  # the validation dataset, shared with workers by fork


# ------------------------------------------------------------------ R-peaks / HRV
def hrv_tracks(ecg, fs, epochs, epoch_s=30):
    out = {k: np.full(epochs, np.nan) for k in ("hr_mean", "log_lf", "log_hf", "log_rmssd")}
    t, rr = clean_rr(r_peaks(ecg, fs))
    if len(rr) < 100:
        return out, 0.0
    hr = 60.0 / rr
    grid = np.arange(0, epochs * epoch_s, 1 / HR_FS)
    series = interp1d(t, hr, bounds_error=False, fill_value=np.nan)(grid)
    gaps = np.interp(grid, t, np.concatenate([[np.inf], np.diff(t)]), left=np.inf, right=np.inf)
    valid = np.isfinite(series) & (gaps < 2.5)
    per = int(epoch_s * HR_FS)
    half = int(150 * HR_FS)
    freqs = np.fft.rfftfreq(2 * half, 1 / HR_FS)
    lf, hf = (freqs >= 0.04) & (freqs < 0.15), (freqs >= 0.15) & (freqs < 0.4)
    win = np.hanning(2 * half)
    epoch_of_beat = (t // epoch_s).astype(int)
    succ = np.abs(np.diff(rr)) * 1000.0
    same = epoch_of_beat[1:] == epoch_of_beat[:-1]
    for e in range(epochs):
        seg = slice(e * per, (e + 1) * per)
        if valid[seg].mean() > 0.8:
            out["hr_mean"][e] = np.nanmean(series[seg][valid[seg]])
        c = e * per + per // 2
        lo, hi = c - half, c + half
        if lo >= 0 and hi <= len(series) and valid[lo:hi].mean() > 0.85:
            s = series[lo:hi].copy()
            v = valid[lo:hi]
            s[~v] = np.interp(np.flatnonzero(~v), np.flatnonzero(v), s[v])
            s = s - np.polyval(np.polyfit(np.arange(len(s)), s, 1), np.arange(len(s)))
            p = np.abs(np.fft.rfft(s * win)) ** 2
            out["log_lf"][e] = np.log(p[lf].sum() + 1e-6)
            out["log_hf"][e] = np.log(p[hf].sum() + 1e-6)
        sel = same & (epoch_of_beat[1:] == e)
        if sel.sum() >= 15:
            out["log_rmssd"][e] = np.log(np.sqrt(np.mean(succ[sel] ** 2)) + 1e-3)
    return out, float(valid.mean())


# ------------------------------------------------------------ breathing features
def breath_features(br, motion, fs, epochs, epoch_s=30):
    per = fs * epoch_s
    feats = []
    for win_s, nbins in ((300, 16), (60, 8)):
        n = win_s * fs
        f = np.fft.rfftfreq(n, 1 / fs)
        edges = np.geomspace(0.05, 2.0, nbins + 1)
        idx = [(f >= edges[i]) & (f < edges[i + 1]) for i in range(nbins)]
        w = np.hanning(n)
        padded = np.pad(br, (n, n))
        rows = np.zeros((epochs, nbins))
        for e in range(epochs):
            c = n + e * per + per // 2
            seg = padded[c - n // 2: c - n // 2 + n]
            p = np.abs(np.fft.rfft((seg - seg.mean()) * w)) ** 2
            rows[e] = [np.log(p[m].sum() + 1e-6) for m in idx]
        feats.append(rows)
    ep = br[: epochs * per].reshape(epochs, per)
    mo = motion[: epochs * per].reshape(epochs, per)
    feats.append(np.stack([np.log(ep.var(1) + 1e-6), mo.mean(1)], 1))
    base = np.concatenate(feats, 1)
    lagged = [np.roll(base, -k, axis=0) for k in LAGS]
    return np.concatenate(lagged, 1), mo.mean(1) < 0.5


# --------------------------------------------------------------------- one night
def load_night(i):
    ds = DS
    rec = ds.recordings[i]
    raw_path = rec.ecg_path.parent.parent / "ecg" / rec.ecg_path.name
    if not raw_path.exists():
        return None
    with np.load(rec.eeg_path) as h:
        spec = h["data"]
    stage = ds._load_stage(rec, spec.shape[1])
    sleep = np.where((stage > 0) & (stage <= 5))[0]
    last_sleep = int(sleep[-1]) if len(sleep) else len(stage) - 1
    eeg_epochs = spec.shape[1]
    breath_path = ds._select_breath_path(rec)
    br, motion = ds.preprocessed_breath(rec, breath_path, last_sleep, eeg_epochs)
    epochs = min(last_sleep + 1, br.shape[0] // ds.samples_per_epoch)
    if epochs < 256:
        return None
    spec = normalize_eeg_spectrogram(spec[:, :epochs], rec.dataset)
    ecg_img, ecg_ok = ds._load_ecg(rec, epochs)
    with np.load(raw_path) as h:
        ecg, fs = h["data"], float(h["fs"])
    hrv, coverage = hrv_tracks(ecg[: int(epochs * 30 * fs)], fs, epochs)
    X, breath_ok = breath_features(br, motion, ds.breath_fs, epochs)
    y = {**hrv}
    for name, band in ECG_BANDS.items():
        rows = ecg_band_rows(band, ecg_img.shape[0])
        y[f"sc_{name}"] = np.where(ecg_ok, ecg_img[rows].mean(0), np.nan)
    rows = ecg_band_rows(ECG_BANDS["hr"], ecg_img.shape[0])
    f_rows = 0.5 * 80.0 ** (np.arange(rows.start, rows.stop) / (ecg_img.shape[0] - 1))
    peak_bpm = np.where(ecg_ok, 60.0 * f_rows[ecg_img[rows].argmax(0)], np.nan)
    for name in ("delta", "sigma"):
        y[f"eeg_{name}"] = spec[band_slice(name, spec.shape[0])].mean(0)
    edge = np.zeros(epochs, bool); edge[3:-3] = True
    return dict(uid=rec.uid, cohort=rec.dataset, X=X.astype(np.float32), ok=breath_ok & edge,
                y={k: v.astype(np.float64) for k, v in y.items()}, coverage=coverage,
                peak_bpm=peak_bpm)


# ------------------------------------------------------------------------- ridge
def ridge(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


def zscore(a, m):
    out = np.full_like(a, np.nan, dtype=np.float64)
    out[m] = (a[m] - a[m].mean(0)) / (a[m].std(0) + 1e-8)
    return out


def window_corrs(pred, true, m):
    rs = []
    for s in range(0, len(true) - 63, WIN_EPOCHS):
        sl = slice(s, s + WIN_EPOCHS)
        mm = m[sl]
        if mm.sum() >= 64:
            a, b = pred[sl][mm], true[sl][mm]
            if a.std() > 0 and b.std() > 0:
                rs.append(np.corrcoef(a, b)[0, 1])
    return rs


def main():
    global DS
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--per-cohort", type=int, default=50)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=100.0)
    a = ap.parse_args()
    cfg = TrainConfig().update_from_yaml(a.config).resolve()
    _, DS = build_datasets(cfg)
    random.seed(0)
    picks = []
    for cohort in sorted({r.dataset for r in DS.recordings}):
        idx = [i for i, r in enumerate(DS.recordings) if r.dataset == cohort and r.ecg_path is not None]
        picks += random.sample(idx, min(a.per_cohort, len(idx)))
    with Pool(a.workers) as pool:
        nights = [n for n in pool.map(load_night, picks, chunksize=1) if n is not None]
    nights = [n for n in nights if n["coverage"] > 0.5]
    cohorts = sorted({n["cohort"] for n in nights})
    print(f"{len(nights)} nights with raw ECG and >50% clean R-R coverage: "
          + ", ".join(f"{c} {sum(n['cohort'] == c for n in nights)}" for c in cohorts), flush=True)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(nights))
    train, test = [nights[i] for i in order[::2]], [nights[i] for i in order[1::2]]
    shuffled = test[1:] + test[:1]

    print(f"\n== over time (within night): Pearson per {WIN_EPOCHS}-epoch window, test nights")
    print(f"{'target':10s} {'real':>7s} {'shuffled':>9s} {'windows':>8s}")
    for tgt in TARGETS:
        def stack(ns, feats_from=None):
            Xs, ys = [], []
            for k, n in enumerate(ns):
                src = feats_from[k] if feats_from else n
                L = min(len(n["y"][tgt]), len(src["X"]))
                m = n["ok"][:L] & src["ok"][:L] & np.isfinite(n["y"][tgt][:L])
                if m.sum() < 64:
                    continue
                Xs.append(zscore(src["X"][:L], m)[m]); ys.append(zscore(n["y"][tgt][:L], m)[m])
            return np.concatenate(Xs), np.concatenate(ys)
        f = ridge(*stack(train), a.alpha)
        res = {}
        for label, feats_from in (("real", None), ("shuffled", shuffled)):
            rs = []
            for k, n in enumerate(test):
                src = feats_from[k] if feats_from else n
                L = min(len(n["y"][tgt]), len(src["X"]))
                m = n["ok"][:L] & src["ok"][:L] & np.isfinite(n["y"][tgt][:L])
                if m.sum() < 64:
                    continue
                pred = np.zeros(L); pred[m] = f(zscore(src["X"][:L], m)[m])
                rs += window_corrs(pred, n["y"][tgt][:L], m)
            res[label] = rs
        print(f"{tgt:10s} {np.mean(res['real']):7.3f} {np.mean(res['shuffled']):9.3f} {len(res['real']):8d}", flush=True)

    print("\n== night level: night mean minus cohort mean, leave-one-out ridge, Pearson r")
    for tgt in TARGETS:
        rows = []
        for n in nights:
            m = n["ok"] & np.isfinite(n["y"][tgt][: len(n["ok"])])
            if m.sum() >= 64:
                rows.append((n["cohort"], n["X"][m].mean(0), n["y"][tgt][: len(m)][m].mean()))
        X = np.stack([r[1] for r in rows]); y = np.array([r[2] for r in rows])
        coh = np.array([r[0] for r in rows])
        for c in set(coh):
            X[coh == c] -= X[coh == c].mean(0); y[coh == c] -= y[coh == c].mean()
        pred = np.array([ridge(np.delete(X, i, 0), np.delete(y, i), a.alpha * 10)(X[i:i + 1])[0] for i in range(len(y))])
        print(f"{tgt:10s} r={np.corrcoef(pred, y)[0, 1]:6.3f}  (n={len(y)})", flush=True)

    print("\n== sanity: R-peak HR vs the scalogram's HR-band peak (bpm), per cohort")
    for c in cohorts:
        a_, b_ = [], []
        for n in nights:
            if n["cohort"] == c:
                m = np.isfinite(n["y"]["hr_mean"]) & np.isfinite(n["peak_bpm"])
                a_.append(n["y"]["hr_mean"][m]); b_.append(n["peak_bpm"][m])
        a_, b_ = np.concatenate(a_), np.concatenate(b_)
        print(f"{c:8s} R-peak median {np.median(a_):5.1f}  scalogram peak median {np.median(b_):5.1f}  "
              f"epochs within 10%: {np.mean(np.abs(a_ - b_) < 0.1 * a_):.0%}")
    cov = np.array([n["coverage"] for n in nights])
    print(f"\nR-R coverage: median {np.median(cov):.2f}, 10th pct {np.percentile(cov, 10):.2f}")


if __name__ == "__main__":
    main()
