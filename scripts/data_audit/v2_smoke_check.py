"""Verify an extract_psg_sessions_v2.py run against the original extraction.

Per session in the v2 tree (or the given stems):
  * v2 breathing length vs EEG length (should match) and vs old breathing
    (old / v2 = 25/24 or ~1.008 where the old file was stretched);
  * breathing -> EEG lag per third of the night with the v2 breathing (0 = aligned);
  * where v2 EEG exists: the narrow 8 Hz peak (S0001 512 Hz alias) old vs v2,
    and the v2 vs old level difference in the 1-20 Hz range (should be ~0).

Usage: python scripts/data_audit/v2_smoke_check.py [SITE ...]
"""
import csv
import os
import sys

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.dirname(__file__))
from drift_check import best_lag, zc  # noqa: E402

OLD = "/orcd/compute/dinaktbi/001/2026/extracted"
NEW = "/orcd/compute/dinaktbi/001/2026/extracted_v2"


def breath_marker(path):
    with np.load(path) as h:
        br, fs = h["data"].astype(np.float64), float(h["fs"])
    spe = int(round(fs * 30))
    T = len(br) // spe
    return np.log(br[: T * spe].reshape(T, spe).std(axis=1) + 1e-6), len(br) / fs / 30


def peak_at(spec, hz):
    s = np.median(spec, axis=1)
    p = s - median_filter(s, size=17, mode="nearest")
    b = int(round(hz * 8))
    return float(p[b - 2 : b + 3].max())


def main(sites):
    for site in sites:
        manifest = os.path.join(NEW, site, "psg_sessions_manifest_subset.csv")
        if not os.path.exists(manifest):
            manifest = os.path.join(NEW, site, "psg_sessions_manifest.csv")
        rows = list(csv.DictReader(open(manifest))) if os.path.exists(manifest) else []
        print(f"== {site}: {len(rows)} sessions in {os.path.basename(manifest)}")
        for r in rows:
            stem = r["stem"]
            line = f"   {stem:26s} {r['status']:9s} fs={r['native_fs']:>4s} wrote={r['written'] or '-':34s}"
            eeg_old = f"{OLD}/{site}/c4_m1_multitaper/{stem}.npz"
            eeg_new = f"{NEW}/{site}/c4_m1_multitaper/{stem}.npz"
            br_new = f"{NEW}/{site}/abdominal/{stem}.npz"
            br_old = f"{OLD}/{site}/abdominal/{stem}.npz"
            eeg_path = eeg_new if os.path.exists(eeg_new) else eeg_old
            if os.path.exists(br_new) and os.path.exists(eeg_path):
                with np.load(eeg_path) as h:
                    spec = h["data"]
                B, br_epochs = breath_marker(br_new)
                T = min(len(B), spec.shape[1])
                E = spec[128:256, :T].mean(axis=0)
                k = T // 3
                thirds = [best_lag(zc(B[i*k:(i+1)*k]), zc(E[i*k:(i+1)*k]))[0] for i in range(3)]
                old_ratio = (breath_marker(br_old)[1] / br_epochs) if os.path.exists(br_old) else float("nan")
                line += f" | breath/EEG {br_epochs / spec.shape[1]:.4f}  old/v2 {old_ratio:.4f}  lag thirds {thirds}"
            if os.path.exists(eeg_new) and os.path.exists(eeg_old):
                with np.load(eeg_old) as h:
                    so = h["data"]
                with np.load(eeg_new) as h:
                    sn = h["data"]
                n = min(so.shape[1], sn.shape[1])
                level = float(np.median(sn[8:160, :n] - so[8:160, :n]))
                line += f" | 8Hz peak old {peak_at(so, 8):+.2f} -> v2 {peak_at(sn, 8):+.2f} dB, 1-20 Hz level v2-old {level:+.2f} dB"
            print(line)


if __name__ == "__main__":
    main(sys.argv[1:] or ["S0001", "I0002", "I0006"])
