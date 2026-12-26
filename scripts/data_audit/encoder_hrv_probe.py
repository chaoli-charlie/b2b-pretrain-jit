"""Did the HRV objective put cardiac information into the breathing encoder?

Uses the SHHS1 breathing-encoder embeddings already extracted for the Cox
pipeline (sleepfm-vs-b2b/extract_jit_embeddings.py: one 768-d token per 60 s,
epoch 0 = recording start, trimmed at the last sleep epoch) and the TRUE HRV
spectrograms (datasets/shhs1_new/hrv_spectrograms) of the same nights.

  A. night level   ridge from the night-mean embedding to true night-level
                   cardiac features (mean HR, HR SD, raw-dB VLF/LF/HF power,
                   LF-HF); 5-fold CV R^2, per encoder.
  B. within night  ridge from each token to the true per-token HRV band power
                   (night-median normalised, as the model's target) and HR,
                   train nights / test nights; score = mean per-night Pearson
                   over time.
  C. similarity    linear CKA between encoders (night means, and tokens).

Usage: python scripts/data_audit/encoder_hrv_probe.py NAME=EMB_DIR [NAME=EMB_DIR ...] [--nights N]
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

HRV_DIR = Path("/orcd/data/dinaktbi/001/b2b/datasets/shhs1_new/hrv_spectrograms")
MANIFEST = "/home/chaoli/sleepfm-vs-b2b/manifest_shhs_cvd.csv"
F = 0.01 * 50 ** (np.arange(256) / 255)
BANDS = {"vlf": (0.01, 0.04), "lf": (0.04, 0.15), "hf": (0.15, 0.4)}
ROWS = {k: (F >= lo) & (F < hi) for k, (lo, hi) in BANDS.items()}


def truth(uid, n_tokens):
    """-> night-level dict, per-token [n_tokens, 4] (vlf, lf, hf, hr), token-valid mask."""
    with np.load(HRV_DIR / f"{uid}.npz") as h:
        d, u, hr = h["data"].astype(np.float32), h["usable"].astype(bool), h["hr_bpm"].astype(np.float32)
    u &= np.isfinite(d).all(0)
    n = min(len(u), 2 * n_tokens)
    if u[:n].sum() < 60:
        return None
    band = np.stack([d[ROWS[k]].mean(0) for k in BANDS], 1)          # [E, 3] raw dB
    night = {"hr_mean": np.nanmean(hr[:n][u[:n]]), "hr_sd": np.nanstd(hr[:n][u[:n]]),
             **{f"{k}_db": np.median(band[:n][u[:n], i]) for i, k in enumerate(BANDS)}}
    night["lf_minus_hf_db"] = night["lf_db"] - night["hf_db"]
    per_epoch = np.concatenate([band, hr[:, None]], 1)[:2 * n_tokens]
    ok = u[:2 * n_tokens] & np.isfinite(per_epoch).all(1)
    per_epoch = np.pad(per_epoch, ((0, max(0, 2 * n_tokens - len(per_epoch))), (0, 0)))
    ok = np.pad(ok, (0, max(0, 2 * n_tokens - len(ok))))
    tok = per_epoch.reshape(n_tokens, 2, 4).mean(1)
    tok_ok = ok.reshape(n_tokens, 2).all(1)
    return night, tok, tok_ok


def ridge_fit(X, Y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    ym = Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ W + ym


def cv_r2(X, Y, alpha, k=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X))
    pred = np.zeros_like(Y)
    for f in range(k):
        te = idx[f::k]; tr = np.setdiff1d(idx, te)
        pred[te] = ridge_fit(X[tr], Y[tr], alpha)(X[te])
    return 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)


def cka(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    return float(np.linalg.norm(A.T @ B) ** 2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("encoders", nargs="+", help="NAME=EMB_DIR")
    ap.add_argument("--nights", type=int, default=0, help="0 = all SHHS1 nights")
    ap.add_argument("--token_nights", type=int, default=1200, help="nights for the within-night probe")
    a = ap.parse_args()
    enc = dict(e.split("=", 1) for e in a.encoders)
    uids = pd.read_csv(MANIFEST, low_memory=False).filename.astype(str).tolist()
    random.seed(0)
    if a.nights:
        uids = random.sample(uids, a.nights)
    night_X = {n: [] for n in enc}; tok_X = {n: [] for n in enc}
    night_Y, tok_Y, tok_M, tok_night = [], [], [], []
    tok_set = set(random.sample(uids, min(a.token_nights, len(uids))))
    kept = 0
    for uid in uids:
        embs = {}
        for n, d in enc.items():
            p = Path(d) / f"shhs1__{uid}.npz"
            if not p.exists():
                break
            embs[n] = np.load(p)["BR"].astype(np.float32)
        if len(embs) != len(enc):
            continue
        L = min(len(v) for v in embs.values())
        t = truth(uid, L)
        if t is None:
            continue
        night, tok, ok = t
        for n in enc:
            night_X[n].append(embs[n][:L].mean(0))
        night_Y.append([night[k] for k in ("hr_mean", "hr_sd", "vlf_db", "lf_db", "hf_db", "lf_minus_hf_db")])
        if uid in tok_set and ok.sum() >= 60:
            z = tok.copy()
            z[ok] = (tok[ok] - tok[ok].mean(0)) / (tok[ok].std(0) + 1e-6)   # within-night, as the target
            for n in enc:
                tok_X[n].append(embs[n][:L][ok])
            tok_Y.append(z[ok]); tok_night.append(np.full(ok.sum(), kept))
        kept += 1
    names = ["hr_mean", "hr_sd", "vlf_db", "lf_db", "hf_db", "lf-hf"]
    Y = np.array(night_Y, dtype=np.float64)
    print(f"{kept} nights; within-night probe on {len(tok_Y)} nights\n")
    print("A. night level: 5-fold CV R^2 from the night-mean embedding")
    print(f"{'encoder':14s}" + "".join(f"{k:>9s}" for k in names))
    for n in enc:
        r2 = cv_r2(np.array(night_X[n], dtype=np.float64), Y, alpha=100.0)
        print(f"{n:14s}" + "".join(f"{v:9.3f}" for v in r2))

    print("\nB. within night: per-night Pearson over time (test nights), token -> true band/HR")
    nid = np.concatenate(tok_night); Yt = np.concatenate(tok_Y)
    uniq = np.unique(nid); rng = np.random.default_rng(1); rng.shuffle(uniq)
    train_n = set(uniq[: len(uniq) // 2])
    tr = np.array([i in train_n for i in nid])
    print(f"{'encoder':14s}" + "".join(f"{k:>9s}" for k in ("vlf", "lf", "hf", "hr")))
    for n in enc:
        Xt = np.concatenate(tok_X[n]).astype(np.float64)
        pred = ridge_fit(Xt[tr], Yt[tr], alpha=1000.0)(Xt[~tr])
        yt, nt = Yt[~tr], nid[~tr]
        rs = []
        for u in np.unique(nt):
            m = nt == u
            if m.sum() >= 30:
                rs.append([np.corrcoef(pred[m, j], yt[m, j])[0, 1] for j in range(4)])
        print(f"{n:14s}" + "".join(f"{v:9.3f}" for v in np.nanmean(rs, 0)))

    print("\nC. linear CKA between encoders (1 = same representation up to rotation/scale)")
    ns = list(enc)
    sub = np.random.default_rng(2).choice(len(np.concatenate(tok_X[ns[0]])), 20000, replace=False)
    for i in range(len(ns)):
        for j in range(i + 1, len(ns)):
            a1, b1 = np.array(night_X[ns[i]]), np.array(night_X[ns[j]])
            a2, b2 = np.concatenate(tok_X[ns[i]])[sub], np.concatenate(tok_X[ns[j]])[sub]
            print(f"  {ns[i]:>12s} vs {ns[j]:<12s} night-mean {cka(a1, b1):.3f}   tokens {cka(a2, b2):.3f}")


if __name__ == "__main__":
    main()
