"""Tests for explicit fold mode, subject-level holdout, and best-checkpoint selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.datasets.paths import (
    carve_subject_holdout,
    load_split_part,
    subject_key,
)
from b2b_jit.train import (
    best_metric_path,
    load_best_metric,
    maybe_save_best_checkpoint,
)


# ------------------------------------------------------------- subject keys


def test_repeat_visits_collapse_onto_one_subject() -> None:
    assert subject_key("shhs1", "shhs1-200001.npz") == subject_key("shhs2", "shhs2-200001.npz")
    assert subject_key("mros1", "mros-visit1-aa0001.npz") == subject_key(
        "mros2", "mros-visit2-aa0001.npz"
    )
    assert subject_key("wsc", "wsc-visit1-10423-nsrr.npz") == subject_key(
        "wsc", "wsc-visit5-10423-nsrr.npz"
    )


def test_distinct_subjects_stay_distinct() -> None:
    assert subject_key("shhs1", "shhs1-200001.npz") != subject_key("shhs1", "shhs1-200002.npz")
    assert subject_key("mgh", "abc.npz") != subject_key("mgh", "abd.npz")


def test_single_visit_datasets_pass_through() -> None:
    assert subject_key("nchsdb", "sub-0001.npz") == ("nchsdb", "sub-0001")


# ----------------------------------------------------------------- holdout


def test_holdout_partitions_without_overlap() -> None:
    entries = {f"mgh/rec{i:04d}.npz" for i in range(100)}
    kept, held = carve_subject_holdout(entries, 0.1, seed=0)
    assert kept | held == entries
    assert not (kept & held)
    assert len(held) == 10


def test_holdout_keeps_all_visits_of_a_subject_together() -> None:
    entries = {
        "shhs1/shhs1-200001.npz", "shhs2/shhs2-200001.npz",
        "shhs1/shhs1-200002.npz", "shhs2/shhs2-200002.npz",
        "wsc/wsc-visit1-500.npz", "wsc/wsc-visit3-500.npz",
    }
    kept, held = carve_subject_holdout(entries, 0.4, seed=1)
    for group in (
        {"shhs1/shhs1-200001.npz", "shhs2/shhs2-200001.npz"},
        {"shhs1/shhs1-200002.npz", "shhs2/shhs2-200002.npz"},
        {"wsc/wsc-visit1-500.npz", "wsc/wsc-visit3-500.npz"},
    ):
        assert group <= kept or group <= held, f"{group} was split across sides"


def test_holdout_is_deterministic_and_order_independent() -> None:
    entries = {f"mgh/rec{i:04d}.npz" for i in range(200)}
    a = carve_subject_holdout(entries, 0.2, seed=7)
    b = carve_subject_holdout(set(reversed(sorted(entries))), 0.2, seed=7)
    assert a == b


def test_holdout_seed_changes_the_partition() -> None:
    entries = {f"mgh/rec{i:04d}.npz" for i in range(200)}
    _, held_a = carve_subject_holdout(entries, 0.2, seed=0)
    _, held_b = carve_subject_holdout(entries, 0.2, seed=1)
    assert held_a != held_b


def test_holdout_never_empty() -> None:
    entries = {"mgh/a.npz", "mgh/b.npz", "mgh/c.npz"}
    _, held = carve_subject_holdout(entries, 0.01, seed=0)
    assert len(held) >= 1


def test_holdout_rejects_degenerate_fractions() -> None:
    entries = {"mgh/a.npz"}
    for fraction in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="fraction must be in"):
            carve_subject_holdout(entries, fraction, seed=0)


# ------------------------------------------------------------- split files


def _write_split(root: Path, name: str, fold: str, parts: dict[str, list[str]]) -> None:
    (root / name).mkdir(parents=True, exist_ok=True)
    for part, lines in parts.items():
        (root / name / f"{part}.{fold}.txt").write_text("\n".join(lines) + "\n")


def test_load_split_part_reads_the_named_part(tmp_path: Path) -> None:
    _write_split(
        tmp_path, "fold", "0",
        {"train": ["shhs1/a.npz", "mgh/b"], "test": ["shhs1/c.npz"]},
    )
    assert load_split_part(tmp_path, "fold/0", "train") == {"shhs1/a.npz", "mgh/b.npz"}
    assert load_split_part(tmp_path, "fold/0", "test") == {"shhs1/c.npz"}


def test_load_split_part_applies_no_visit_expansion(tmp_path: Path) -> None:
    """Unlike load_fold, this is a literal allowlist -- no sibling visits added."""
    _write_split(tmp_path, "fold", "0", {"train": ["shhs1/shhs1-200001.npz"]})
    assert load_split_part(tmp_path, "fold/0", "train") == {"shhs1/shhs1-200001.npz"}


def test_load_split_part_missing_file_raises(tmp_path: Path) -> None:
    _write_split(tmp_path, "fold", "0", {"train": ["mgh/a.npz"]})
    with pytest.raises(FileNotFoundError):
        load_split_part(tmp_path, "fold/0", "val")


# ------------------------------------------------------------------ config


def test_explicit_mode_requires_a_fold() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({"split_mode": "explicit", "var_split": "", "output_dir": "/tmp/x"})
    with pytest.raises(ValueError, match="requires var_split"):
        cfg.resolve()


def test_unknown_split_mode_rejected() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({"split_mode": "nonsense", "output_dir": "/tmp/x"})
    with pytest.raises(ValueError, match="split_mode must be"):
        cfg.resolve()


def test_unknown_val_split_part_rejected() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({"val_split_part": "train", "output_dir": "/tmp/x"})
    with pytest.raises(ValueError, match="val_split_part must be"):
        cfg.resolve()


def test_bad_holdout_fraction_rejected() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({"holdout_frac": 0.0, "output_dir": "/tmp/x"})
    with pytest.raises(ValueError, match="holdout_frac must be"):
        cfg.resolve()


def test_bad_best_metric_mode_rejected() -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({"best_metric_mode": "lowest", "output_dir": "/tmp/x"})
    with pytest.raises(ValueError, match="best_metric_mode must be"):
        cfg.resolve()


def test_defaults_preserve_the_old_behaviour() -> None:
    cfg = TrainConfig()
    assert cfg.split_mode == "exclude"
    assert cfg.best_metric == ""


# -------------------------------------------------------- best checkpoint


class _Tiny(torch.nn.Module):
    def __init__(self, value: float = 0.0) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((2,), value))


def _best_cfg(tmp_path: Path, mode: str = "min") -> TrainConfig:
    cfg = TrainConfig()
    cfg.update_from_mapping(
        {
            "output_dir": str(tmp_path),
            "best_metric": "val/ema/l1_all",
            "best_metric_mode": mode,
        }
    )
    return cfg


def test_first_evaluation_becomes_the_best(tmp_path: Path) -> None:
    cfg = _best_cfg(tmp_path)
    value = maybe_save_best_checkpoint(
        cfg, _Tiny(), _Tiny(), 100, {"val/ema/l1_all": 0.20}, None
    )
    assert value == 0.20
    assert (tmp_path / "checkpoints" / "best_checkpoint.pt").is_file()
    assert json.loads(best_metric_path(cfg).read_text())["step"] == 100


def test_worse_score_does_not_overwrite(tmp_path: Path) -> None:
    cfg = _best_cfg(tmp_path)
    maybe_save_best_checkpoint(cfg, _Tiny(1.0), _Tiny(1.0), 100, {"val/ema/l1_all": 0.20}, None)
    value = maybe_save_best_checkpoint(
        cfg, _Tiny(9.0), _Tiny(9.0), 200, {"val/ema/l1_all": 0.30}, 0.20
    )
    assert value == 0.20
    saved = torch.load(tmp_path / "checkpoints" / "best_checkpoint.pt", weights_only=False)
    assert saved["step"] == 100
    torch.testing.assert_close(saved["model"]["weight"], torch.ones(2))


def test_better_score_overwrites(tmp_path: Path) -> None:
    cfg = _best_cfg(tmp_path)
    maybe_save_best_checkpoint(cfg, _Tiny(1.0), _Tiny(1.0), 100, {"val/ema/l1_all": 0.20}, None)
    value = maybe_save_best_checkpoint(
        cfg, _Tiny(5.0), _Tiny(5.0), 200, {"val/ema/l1_all": 0.10}, 0.20
    )
    assert value == 0.10
    saved = torch.load(tmp_path / "checkpoints" / "best_checkpoint.pt", weights_only=False)
    assert saved["step"] == 200
    assert saved["metric_value"] == 0.10


def test_max_mode_prefers_larger(tmp_path: Path) -> None:
    cfg = _best_cfg(tmp_path, mode="max")
    cfg.update_from_mapping({"best_metric": "val/ema/b2b_corr_all"})
    first = maybe_save_best_checkpoint(
        cfg, _Tiny(), _Tiny(), 100, {"val/ema/b2b_corr_all": 0.70}, None
    )
    second = maybe_save_best_checkpoint(
        cfg, _Tiny(), _Tiny(), 200, {"val/ema/b2b_corr_all": 0.80}, first
    )
    third = maybe_save_best_checkpoint(
        cfg, _Tiny(), _Tiny(), 300, {"val/ema/b2b_corr_all": 0.75}, second
    )
    assert (first, second, third) == (0.70, 0.80, 0.80)


def test_best_metric_survives_a_requeue(tmp_path: Path) -> None:
    """A preemption must not let a worse checkpoint be re-anointed."""
    cfg = _best_cfg(tmp_path)
    maybe_save_best_checkpoint(cfg, _Tiny(), _Tiny(), 100, {"val/ema/l1_all": 0.15}, None)
    assert load_best_metric(cfg) == 0.15
    value = maybe_save_best_checkpoint(
        cfg, _Tiny(), _Tiny(), 200, {"val/ema/l1_all": 0.40}, load_best_metric(cfg)
    )
    assert value == 0.15
    saved = torch.load(tmp_path / "checkpoints" / "best_checkpoint.pt", weights_only=False)
    assert saved["step"] == 100


def test_missing_metric_is_reported_not_fatal(tmp_path: Path) -> None:
    cfg = _best_cfg(tmp_path)
    value = maybe_save_best_checkpoint(cfg, _Tiny(), _Tiny(), 100, {"val/ema/mse": 0.1}, None)
    assert value is None
    assert not (tmp_path / "checkpoints" / "best_checkpoint.pt").exists()


def test_non_finite_metric_is_skipped(tmp_path: Path) -> None:
    cfg = _best_cfg(tmp_path)
    value = maybe_save_best_checkpoint(
        cfg, _Tiny(), _Tiny(), 100, {"val/ema/l1_all": float("nan")}, None
    )
    assert value is None
    assert not (tmp_path / "checkpoints" / "best_checkpoint.pt").exists()


def test_disabled_by_default(tmp_path: Path) -> None:
    cfg = TrainConfig()
    cfg.update_from_mapping({"output_dir": str(tmp_path)})
    value = maybe_save_best_checkpoint(
        cfg, _Tiny(), _Tiny(), 100, {"val/ema/l1_all": 0.1}, None
    )
    assert value is None
    assert not (tmp_path / "checkpoints").exists()


def test_best_checkpoint_is_exempt_from_save_keep_glob(tmp_path: Path) -> None:
    """save_keep prunes checkpoint_*.pt; the best file must not match that."""
    cfg = _best_cfg(tmp_path)
    maybe_save_best_checkpoint(cfg, _Tiny(), _Tiny(), 100, {"val/ema/l1_all": 0.1}, None)
    checkpoint_dir = tmp_path / "checkpoints"
    assert not list(checkpoint_dir.glob("checkpoint_*.pt"))
    assert (checkpoint_dir / "best_checkpoint.pt").is_file()


def test_unreadable_best_metric_file_is_ignored(tmp_path: Path) -> None:
    cfg = _best_cfg(tmp_path)
    best_metric_path(cfg).write_text("not json")
    assert load_best_metric(cfg) is None
