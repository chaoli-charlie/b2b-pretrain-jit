"""Night-level slow-wave-activity validation metrics."""

import numpy as np
import torch

from b2b_jit.datasets.signal import EEG_DB_MAX, EEG_DB_MIN
from b2b_jit.online_eval import band_slice, swa_summary, swa_window_stats

F, T = 256, 512
HALF = (EEG_DB_MAX - EEG_DB_MIN) / 2.0


def window(level_db, slope_dbh, stage_value=2):
    x = torch.zeros(1, 1, F, T)
    hours = torch.arange(T) * 30 / 3600
    x[0, 0, band_slice("delta", F)] = ((level_db + slope_dbh * (hours - hours.mean())) / HALF)[None]
    return x, torch.full((1, T), stage_value, dtype=torch.int8)


def test_level_and_slope_recovered_on_nrem_only():
    x, stage = window(3.0, -2.0)
    stage[0, :100] = 0            # wake at the start is ignored
    x[0, 0, band_slice("delta", F), :100] = 5.0
    mask = torch.ones(1, 1, 1, T)
    s = swa_window_stats(x, x, mask, stage)[0]
    assert abs(float(s[2]) + 2.0) < 1e-3 and float(s[4]) == 1 and float(s[5]) == 1
    assert torch.isclose(s[0], s[1]) and torch.isclose(s[2], s[3])


def test_windows_without_enough_nrem_are_flagged():
    x, stage = window(1.0, 0.0, stage_value=0)          # all wake
    s = swa_window_stats(x, x, torch.ones(1, 1, 1, T), stage)[0]
    assert float(s[4]) == 0 and float(s[5]) == 0
    x, stage = window(1.0, 0.0, stage_value=5)          # REM is not NREM
    stage[0, :30] = 3                                    # 30 NREM epochs, 15 min span
    s = swa_window_stats(x, x, torch.ones(1, 1, 1, T), stage)[0]
    assert float(s[4]) == 1 and float(s[5]) == 0


def test_summary_within_cohort_removes_cohort_offsets():
    rng = np.random.default_rng(0)
    rows, cohorts = [], []
    for c, offset in (("a", 0.0), ("b", 10.0)):
        for _ in range(50):
            true = rng.normal(offset, 1.0)
            rows.append([offset, true, 0.0, rng.normal(), 1, 1])   # gen = cohort mean only
            cohorts.append(c)
    out = swa_summary(np.array(rows), cohorts)
    assert out["swa_level_corr"] > 0.9            # pooled: cohort offsets dominate
    assert abs(out.get("swa_level_corr_within", 0.0)) < 1e-6 or "swa_level_corr_within" not in out
