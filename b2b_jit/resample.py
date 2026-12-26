"""Label-frequency resampling of training recordings, ported from b2b-pretrain-charlie.

Mirrors ``data_p2p/resample_weights.py`` there (``--resample_by_label_weight``):
rare diseases and medications are oversampled so the model sees more of the
long tail.

For each label ``c`` with ``f(c)`` positive TRAINING recordings,

    w(c) = max(1, sqrt(t / (f(c) + f0)))

with ``t`` the reference frequency (default: the per-cohort median positive
count) and ``f0`` optional additive smoothing. A recording's weight is the MAX
over its positive labels, capped at ``cap``; a recording with no positive label
(or no label row) keeps weight 1. HSP and NSRR are weighted separately, since
their label vocabularies and base rates differ.

One deliberate difference: charlie maps an HSP uid to its patient id by
stripping ``sub-<SITE>`` only, so a repeat session (``sub-I0006179014829-2``)
keeps its ``-2`` and finds no patient row. The HSP labels are per patient (max
over sessions), so here the session suffix is dropped too.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

HSP_SITES = frozenset({"I0002", "I0003", "I0004", "I0006", "S0001"})
_SESSION_SUFFIX = re.compile(r"-\d+$")


def hsp_patient_id(uid: str, dataset: str) -> str:
    """``sub-<SITE><pid>[-<session>]`` -> ``<pid>``."""
    prefix = f"sub-{dataset}"
    pid = uid[len(prefix):] if uid.startswith(prefix) else uid
    return _SESSION_SUFFIX.sub("", pid)


def load_nsrr_positive_labels(csv_path: str) -> dict[tuple[str, str], frozenset[str]]:
    """(dataset, uid) -> positive label columns, from disease_labels_expanded.csv."""
    df = pd.read_csv(csv_path)
    # 146 rows of disease_labels_expanded.csv have no filename; older pandas
    # (charlie's) turned them into the string "nan", which matches nothing.
    df = df[df["filename"].notna() & df["dataset"].notna()]
    label_cols = [c for c in df.columns if c not in ("dataset", "filename")]
    values = df[label_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    cols = np.array(label_cols)
    out = {}
    for ds, fn, row in zip(df["dataset"].astype(str), df["filename"].astype(str), values):
        out[(ds, fn.removesuffix(".npz"))] = frozenset(cols[row == 1].tolist())
    return out


def load_hsp_positive_labels(csv_path: str) -> dict[str, frozenset[str]]:
    """BDSPPatientID -> positive dis_*/med_* columns, max over the patient's sessions."""
    label_cols = [
        c for c in pd.read_csv(csv_path, nrows=0).columns
        if c.startswith("dis_") or c.startswith("med_")
    ]
    df = pd.read_csv(csv_path, usecols=["BDSPPatientID"] + label_cols)
    flags = df[label_cols].apply(pd.to_numeric, errors="coerce")
    flags.insert(0, "BDSPPatientID", df["BDSPPatientID"].astype(str).str.strip())
    per_patient = flags.groupby("BDSPPatientID").max()
    cols = np.array(label_cols)
    return {
        str(pid): frozenset(cols[row == 1].tolist())
        for pid, row in zip(per_patient.index, per_patient[label_cols].to_numpy())
    }


def compute_label_weights(
    freq: Counter, t: float | None = None, smooth_f0: float = 0.0
) -> tuple[dict[str, float], float]:
    """{label: positive count} -> ({label: weight}, t used)."""
    positive = [c for c in freq.values() if c > 0]
    if not positive:
        return {label: 1.0 for label in freq}, 0.0
    if t is None:
        t = float(np.median(positive))
    weights = {
        label: max(1.0, math.sqrt(t / (f + smooth_f0))) if f > 0 else 1.0
        for label, f in freq.items()
    }
    return weights, t


def build_sample_weights(
    recordings,
    nsrr_csv: str | None = None,
    hsp_csv: str | None = None,
    t: float | None = None,
    cap: float = 10.0,
    smooth_f0: float = 0.0,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """Per-recording sampling weights, aligned with ``recordings`` order.

    ``recordings`` is the training set's flat list of
    :class:`~b2b_jit.datasets.paths.Recording` (ConcatDataset order).
    """
    nsrr = load_nsrr_positive_labels(nsrr_csv) if nsrr_csv else {}
    hsp = load_hsp_positive_labels(hsp_csv) if hsp_csv else {}
    records = []
    for rec in recordings:
        if rec.dataset in HSP_SITES:
            records.append(("hsp", hsp.get(hsp_patient_id(rec.uid, rec.dataset), frozenset())))
        else:
            records.append(("nsrr", nsrr.get((rec.dataset, rec.uid), frozenset())))

    freq = {"nsrr": Counter(), "hsp": Counter()}
    for cohort, labels in records:
        freq[cohort].update(labels)
    label_weights, t_used = {}, {}
    for cohort in ("nsrr", "hsp"):
        label_weights[cohort], t_used[cohort] = compute_label_weights(
            freq[cohort], t=t, smooth_f0=smooth_f0
        )

    weights = np.ones(len(records), dtype=np.float64)
    for i, (cohort, labels) in enumerate(records):
        if labels:
            weights[i] = min(cap, max(label_weights[cohort].get(l, 1.0) for l in labels))

    stats = {
        "n": len(records),
        "n_hsp": sum(c == "hsp" for c, _ in records),
        "labelled": {c: sum(1 for k, l in records if k == c and l) for c in ("nsrr", "hsp")},
        "t": t_used,
        "mean_weight": float(weights.mean()),
        "frac_upsampled": float((weights > 1.0).mean()),
        "frac_at_cap": float((weights >= cap - 1e-9).mean()),
    }
    if verbose:
        print(
            f"[resample] {stats['n']} training recordings (HSP={stats['n_hsp']}, "
            f"NSRR={stats['n'] - stats['n_hsp']}); with labels: NSRR "
            f"{stats['labelled']['nsrr']}, HSP {stats['labelled']['hsp']}"
            f"{'' if hsp_csv else ' (no hsp_csv: HSP recordings keep weight 1)'}; "
            f"t={ {k: round(v) for k, v in t_used.items()} } cap={cap} | "
            f"mean weight {stats['mean_weight']:.3f}, "
            f"{100 * stats['frac_upsampled']:.1f}% upsampled, "
            f"{100 * stats['frac_at_cap']:.1f}% at cap",
            flush=True,
        )
    return weights, stats
