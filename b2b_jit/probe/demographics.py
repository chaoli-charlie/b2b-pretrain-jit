"""Age, sex and BMI per subject, harmonised across cohorts.

Used as both a fusion input and a standalone baseline. The baseline matters:
age and sex predict medication use substantially on their own, so a
representation+demographics number is uninterpretable without knowing what
demographics alone achieve.

One deliberate choice. BMI is absent for bwh entirely, and bwh is 66% of the
benzo positives at ~5x the prevalence of the other cohorts. A missingness
indicator for BMI would therefore act as a cohort indicator and leak that
prevalence difference straight into the features, so missing BMI is imputed
from the GLOBAL median with no indicator column.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

# Per-cohort source file, id column, and the BMI column name (None = absent).
# `age` and `gender` are already harmonised in the NSRR augmented files.
COHORT_SOURCES: dict[str, dict] = {
    "shhs1": {"file": "shhs1-dataset-augmented.csv", "id": "nsrrid",
              "age": "age", "sex": "gender", "bmi": "bmi_s1"},
    "shhs2": {"file": "shhs2-dataset-augmented.csv", "id": "nsrrid",
              "age": "age", "sex": "gender", "bmi": "bmi_s2"},
    "mros1": {"file": "mros1-dataset-augmented.csv", "id": "nsrrid",
              "age": "age", "sex": "gender", "bmi": "hwbmi"},
    "mros2": {"file": "mros2-dataset-augmented.csv", "id": "nsrrid",
              "age": "age", "sex": "gender", "bmi": "hwbmi"},
    "bwh":   {"file": "bwh-dataset-augmented.csv", "id": "uid",
              "age": "mit_age", "sex": "mit_gender", "bmi": None},
}

FIELDS = ("age", "sex", "bmi")


def uid_to_source_id(dataset: str, uid: str) -> str:
    """Label-file uid -> the id used in that cohort's demographics CSV.

    shhs1-200001 -> 200001;  mros-visit1-aa0001 -> AA0001;  bwh-<hash> -> <hash>
    """
    if dataset in ("shhs1", "shhs2"):
        return uid.split("-", 1)[1] if "-" in uid else uid
    if dataset in ("mros1", "mros2"):
        return uid.split("-")[-1].upper()
    if dataset == "bwh":
        return uid.split("-", 1)[1] if "-" in uid else uid
    return uid


def _number(value: str) -> float | None:
    value = (value or "").strip()
    if value == "" or value.lower() in {"na", "nan", "null", "."}:
        return None
    try:
        out = float(value)
    except ValueError:
        return None
    return None if not np.isfinite(out) else out


def load_demographics(csv_root: str | Path) -> dict[tuple[str, str], dict]:
    """``{(dataset, source_id): {"age": .., "sex": .., "bmi": ..}}``.

    ``sex`` is normalised to 0/1 from whatever coding the cohort uses; the
    mapping is arbitrary but consistent, which is all a classifier needs.
    """
    csv_root = Path(csv_root)
    table: dict[tuple[str, str], dict] = {}
    for cohort, spec in COHORT_SOURCES.items():
        path = csv_root / spec["file"]
        if not path.is_file():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                key = (cohort, (row.get(spec["id"]) or "").strip())
                if not key[1]:
                    continue
                sex = _number(row.get(spec["sex"], ""))
                table[key] = {
                    "age": _number(row.get(spec["age"], "")),
                    # Cohorts code sex as 1/2 or 0/1; map to 0/1 either way.
                    "sex": None if sex is None else float(sex >= 1.5),
                    "bmi": _number(row.get(spec["bmi"], "")) if spec["bmi"] else None,
                }
    return table


def build_matrix(
    table: dict[tuple[str, str], dict],
    datasets: list[str],
    uids: list[str],
    fields: tuple[str, ...] = FIELDS,
) -> tuple[np.ndarray, dict]:
    """Standardised demographic matrix ``(n_subjects, len(fields))``.

    Continuous fields are z-scored on the observed values and missing entries
    imputed at the global mean (i.e. 0 after scaling); no missingness
    indicators, for the cohort-leak reason in the module docstring.
    """
    raw = np.full((len(uids), len(fields)), np.nan, dtype=np.float64)
    for row, (dataset, uid) in enumerate(zip(datasets, uids)):
        entry = table.get((dataset, uid_to_source_id(dataset, uid)))
        if entry is None:
            continue
        for col, field in enumerate(fields):
            value = entry.get(field)
            if value is not None:
                raw[row, col] = value

    stats = {}
    out = np.zeros_like(raw, dtype=np.float32)
    for col, field in enumerate(fields):
        column = raw[:, col]
        seen = np.isfinite(column)
        if not seen.any():
            stats[field] = {"coverage": 0.0}
            continue
        if field == "sex":
            filled = np.where(seen, column, np.nanmedian(column[seen]))
            out[:, col] = filled
        else:
            mean = float(column[seen].mean())
            std = float(column[seen].std()) or 1.0
            filled = np.where(seen, column, mean)
            out[:, col] = (filled - mean) / std
        stats[field] = {
            "coverage": float(seen.mean()),
            "mean": float(column[seen].mean()),
            "std": float(column[seen].std()),
        }
    return out, stats
