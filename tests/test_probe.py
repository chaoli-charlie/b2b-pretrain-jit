"""Tests for the downstream probe: taps, bagging, caching, head training."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.datasets.signal import preprocess_breathing
from b2b_jit.model import Breath2EEGDenoiser
from b2b_jit.probe.dataset import (
    BreathBagDataset,
    bag_collate,
    build_probe_entries,
    label_universe,
    load_label_map,
)
from b2b_jit.probe.encoder import TAPS, ProbeEncoder
from b2b_jit.probe.extract import group_tokens, load_cache, save_cache
from b2b_jit.probe.heads import EMAModel, MILAttentionGating, ProbeHead, pad_bags
from b2b_jit.probe.optim import LARS, adjust_learning_rate


def tiny_config() -> TrainConfig:
    cfg = TrainConfig()
    cfg.update_from_mapping(
        {
            "freq_bins": 32,
            "crop_len": 16,
            "eeg_patch_freq": 16,
            "eeg_patch_time": 8,
            "breath_patch_epochs": 4,
            "hidden_size": 32,
            "depth_double": 2,
            "breath_preamble_depth": 1,
            "num_heads": 2,
            "head_dim": 16,
            "pca_channels": 8,
            "output_dir": "/tmp/probe_test",
        }
    )
    cfg.resolve()
    return cfg


def tiny_model(cfg: TrainConfig) -> Breath2EEGDenoiser:
    return Breath2EEGDenoiser(
        freq_bins=cfg.freq_bins,
        time_bins=cfg.crop_len,
        patch_freq=cfg.eeg_patch_freq,
        patch_time=cfg.eeg_patch_time,
        breath_fs=cfg.breath_fs,
        epoch_seconds=cfg.epoch_seconds,
        breath_patch_epochs=cfg.breath_patch_epochs,
        hidden_size=cfg.hidden_size,
        depth_double=cfg.depth_double,
        breath_preamble_depth=cfg.breath_preamble_depth,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        mlp_ratio=cfg.mlp_ratio,
        pca_channels=cfg.pca_channels,
        final_layer_zero=cfg.final_layer_zero,
        rms_affine=cfg.rms_affine,
        qk_norm=cfg.qk_norm,
        attention_impl=cfg.attention_impl,
        time_conditioning=cfg.time_conditioning,
    ).eval()


# ---------------------------------------------------------------- taps


@pytest.mark.parametrize("tap", ["preamble", "joint_breath", "joint_eeg"])
def test_tap_shapes(tap: str) -> None:
    cfg = tiny_config()
    encoder = ProbeEncoder(tiny_model(cfg), cfg, tap=tap)
    breath = torch.randn(3, 1, cfg.breath_samples)
    with torch.no_grad():
        out = encoder(breath)
    assert out.shape == (3, encoder.tokens_per_crop, encoder.embed_dim)


def test_spec_tap_shape() -> None:
    """The spec tap segments time like EEGBagDataset does, so that generated
    and real spectrograms are compared on identical featurisation."""
    cfg = tiny_config()
    encoder = ProbeEncoder(
        tiny_model(cfg), cfg, tap="spec", sampling_steps=2, spec_token_groups=4
    )
    breath = torch.randn(2, 1, cfg.breath_samples)
    with torch.no_grad():
        out = encoder(breath)
    assert out.shape == (2, 4, 2 * cfg.freq_bins)
    assert encoder.embed_dim == 2 * cfg.freq_bins
    assert encoder.tokens_per_crop == 4


def test_spec_tap_rejects_indivisible_grouping() -> None:
    cfg = tiny_config()
    encoder = ProbeEncoder(
        tiny_model(cfg), cfg, tap="spec", sampling_steps=1, spec_token_groups=5
    )
    with pytest.raises(ValueError, match="not divisible by spec_token_groups"):
        with torch.no_grad():
            encoder(torch.randn(1, 1, cfg.breath_samples))


def test_spec_tap_uses_checkpoint_sampling_steps() -> None:
    """sampling_steps=0 means 'whatever this checkpoint was evaluated with'."""
    cfg = tiny_config()
    cfg.update_from_mapping({"eval_sampling_steps": 1})
    cfg.resolve()
    encoder = ProbeEncoder(tiny_model(cfg), cfg, tap="spec", sampling_steps=0)
    assert encoder.sampling_steps == 1


def test_taps_are_deterministic_and_breath_dependent() -> None:
    """A crop's representation must depend on its breathing only.

    Seeding the noise per crop from a shared stream would make the value depend
    on batch position; broadcasting one draw is what keeps this true.
    """
    cfg = tiny_config()
    encoder = ProbeEncoder(tiny_model(cfg), cfg, tap="joint_breath")
    breath = torch.randn(4, 1, cfg.breath_samples)
    with torch.no_grad():
        first = encoder(breath)
        again = encoder(breath)
        subset = encoder(breath[:2])
    assert torch.equal(first, again)
    torch.testing.assert_close(first[:2], subset)
    assert not torch.allclose(first[0], first[1])


def test_preamble_ignores_eeg_noise_seed() -> None:
    cfg = tiny_config()
    model = tiny_model(cfg)
    breath = torch.randn(2, 1, cfg.breath_samples)
    with torch.no_grad():
        a = ProbeEncoder(model, cfg, tap="preamble", noise_seed=0)(breath)
        b = ProbeEncoder(model, cfg, tap="preamble", noise_seed=99)(breath)
    assert torch.equal(a, b)


def test_joint_tap_uses_noise_seed() -> None:
    cfg = tiny_config()
    model = tiny_model(cfg)
    breath = torch.randn(2, 1, cfg.breath_samples)
    with torch.no_grad():
        a = ProbeEncoder(model, cfg, tap="joint_breath", noise_seed=0)(breath)
        b = ProbeEncoder(model, cfg, tap="joint_breath", noise_seed=99)(breath)
    assert not torch.allclose(a, b)


def test_unknown_tap_rejected() -> None:
    cfg = tiny_config()
    with pytest.raises(ValueError, match="unknown tap"):
        ProbeEncoder(tiny_model(cfg), cfg, tap="nonsense")
    assert set(TAPS) == {"preamble", "joint_breath", "joint_eeg", "spec"}


# ---------------------------------------------------------------- bagging


def _write_breath(path: Path, epochs: int, fs: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    data = rng.standard_normal(epochs * 30 * fs).astype(np.float32)
    np.savez(path, data=data, fs=np.array(fs))


def test_bag_splits_night_into_crops(tmp_path: Path) -> None:
    path = tmp_path / "shhs1_new" / "abdominal" / "rec-1.npz"
    _write_breath(path, epochs=40)
    dataset = BreathBagDataset([(path, 1)], crop_len=16, train=False)
    bag, mask, label = dataset[0]
    assert label == 1
    assert bag.shape == (2, 1, 16 * 30 * 10)  # 40 epochs -> two whole crops


def test_short_night_is_padded_to_one_crop(tmp_path: Path) -> None:
    path = tmp_path / "shhs1_new" / "abdominal" / "rec-2.npz"
    _write_breath(path, epochs=5)
    dataset = BreathBagDataset([(path, 0)], crop_len=16, train=False)
    bag, _, _ = dataset[0]
    assert bag.shape == (1, 1, 16 * 30 * 10)
    assert torch.equal(bag[0, 0, 5 * 30 * 10 :], torch.zeros(11 * 30 * 10))


def test_max_crops_takes_the_middle(tmp_path: Path) -> None:
    path = tmp_path / "shhs1_new" / "abdominal" / "rec-3.npz"
    _write_breath(path, epochs=80)
    full = BreathBagDataset([(path, 0)], crop_len=16, train=False)[0][0]
    capped = BreathBagDataset([(path, 0)], crop_len=16, train=False, max_crops=2)[0][0]
    assert full.shape[0] == 5 and capped.shape[0] == 2
    torch.testing.assert_close(capped, full[1:3])


def test_bag_uses_parity_verified_preprocessing(tmp_path: Path) -> None:
    path = tmp_path / "shhs1_new" / "abdominal" / "rec-4.npz"
    _write_breath(path, epochs=16)
    with np.load(path) as handle:
        raw = handle["data"]
    expected = preprocess_breathing(raw, 10)
    bag, _, _ = BreathBagDataset([(path, 0)], crop_len=16, train=False)[0]
    np.testing.assert_array_equal(bag[0, 0].numpy(), expected)


def test_bag_collate_keeps_variable_sizes() -> None:
    batch = [
        (torch.zeros(2, 1, 8), torch.ones(2, 4, dtype=torch.bool), 1),
        (torch.zeros(3, 1, 8), torch.ones(3, 4, dtype=torch.bool), 0),
    ]
    bags, masks, labels = bag_collate(batch)
    assert [bag.shape[0] for bag in bags] == [2, 3]
    assert [mask.shape[0] for mask in masks] == [2, 3]
    assert labels.tolist() == [1, 0]


def test_bag_mask_is_all_usable_when_masking_is_off() -> None:
    """Masking off must be a no-op, not a silently different condition."""
    import numpy as np
    from pathlib import Path as _Path
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = _Path(tmp) / "shhs1_new" / "abdominal" / "rec.npz"
        path.parent.mkdir(parents=True)
        rng = np.random.default_rng(0)
        np.savez(path, data=rng.standard_normal(16 * 30 * 10).astype(np.float32), fs=np.array(10))
        _, mask, _ = BreathBagDataset([(path, 0)], crop_len=16, train=False)[0]
        assert mask.dtype == torch.bool and mask.all()


def test_bag_mask_flags_a_movement_burst() -> None:
    import numpy as np
    from pathlib import Path as _Path
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = _Path(tmp) / "shhs1_new" / "abdominal" / "rec.npz"
        path.parent.mkdir(parents=True)
        rng = np.random.default_rng(0)
        data = rng.standard_normal(16 * 30 * 10).astype(np.float32)
        data[:1800] *= 60.0
        np.savez(path, data=data, fs=np.array(10))
        _, mask, _ = BreathBagDataset(
            [(path, 0)], crop_len=16, train=False, artifact_mask=True
        )[0]
        assert not mask.all(), "a 60x burst should flag at least one token"


# ---------------------------------------------------------------- splits


def _write_split(root: Path, name: str, train: list[str], test: list[str]) -> None:
    (root / name).mkdir(parents=True, exist_ok=True)
    (root / name / "train.0.txt").write_text("\n".join(train) + "\n")
    (root / name / "test.0.txt").write_text("\n".join(test) + "\n")


def test_entries_follow_the_fold(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    for uid in ("a", "b", "c"):
        _write_breath(data_root / "shhs1_new" / "abdominal" / f"{uid}.npz", epochs=16)
    split_root = tmp_path / "splits"
    _write_split(split_root, "allds", ["shhs1/a.npz", "shhs1/b.npz"], ["shhs1/c.npz"])

    entries, stats = build_probe_entries(
        {"a", "b", "c"}, split_root, "allds/0", data_root, channel="abdominal"
    )
    by_uid = {uid: is_val for _, _, uid, is_val in entries}
    assert by_uid == {"a": False, "b": False, "c": True}
    assert stats["train"] == 2 and stats["val"] == 1


def test_entries_fall_back_to_thorax(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _write_breath(data_root / "bwh_new" / "thorax" / "x.npz", epochs=16)
    split_root = tmp_path / "splits"
    _write_split(split_root, "allds", ["bwh/x.npz"], ["bwh/x.npz"])
    entries, _ = build_probe_entries({"x"}, split_root, "allds/0", data_root)
    assert entries[0][0].parent.name == "thorax"


def test_entries_skip_unlabelled_and_missing(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _write_breath(data_root / "shhs1_new" / "abdominal" / "present.npz", epochs=16)
    split_root = tmp_path / "splits"
    _write_split(
        split_root, "allds", ["shhs1/present.npz", "shhs1/gone.npz"], ["shhs1/nolabel.npz"]
    )
    entries, stats = build_probe_entries(
        {"present", "gone"}, split_root, "allds/0", data_root
    )
    assert [uid for _, _, uid, _ in entries] == ["present"]
    assert stats["no_file"] == 1 and stats["not_in_csv"] == 1


# ---------------------------------------------------------------- labels


def _write_labels(path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "filename", "hypertension", "diabetes"])
        writer.writerow(["shhs1", "a", "1", ""])
        writer.writerow(["shhs1", "b", "0", "1"])
        writer.writerow(["shhs1", "c", "", ""])


def test_label_map_drops_blank_cells(tmp_path: Path) -> None:
    csv_path = tmp_path / "labels.csv"
    _write_labels(csv_path)
    assert load_label_map(csv_path, "hypertension") == {"a": 1, "b": 0}
    assert load_label_map(csv_path, "diabetes") == {"b": 1}
    assert label_universe(csv_path) == {"a", "b", "c"}


def test_unknown_disease_column_is_an_error(tmp_path: Path) -> None:
    csv_path = tmp_path / "labels.csv"
    _write_labels(csv_path)
    with pytest.raises(ValueError, match="not in"):
        load_label_map(csv_path, "not_a_disease")


# ---------------------------------------------------------------- cache


def test_group_tokens_averages_consecutive_tokens() -> None:
    rep = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)
    grouped = group_tokens(rep, 4)
    assert grouped.shape == (2, 4, 3)
    torch.testing.assert_close(grouped[0, 0], rep[0, 0:2].mean(dim=0))


def test_group_tokens_rejects_indivisible() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        group_tokens(torch.zeros(1, 7, 3), 4)


def test_group_tokens_passes_through_when_not_reducing() -> None:
    rep = torch.zeros(1, 4, 3)
    assert group_tokens(rep, 4).shape == (1, 4, 3)
    assert group_tokens(rep, 0).shape == (1, 4, 3)


def test_cache_roundtrip_preserves_ragged_subjects(tmp_path: Path) -> None:
    reps = [
        np.arange(6, dtype=np.float16).reshape(2, 3),
        np.arange(9, dtype=np.float16).reshape(3, 3),
    ]
    labels = np.array([0, 1])
    meta = {"embed_dim": 3, "uids": ["a", "b"]}
    path = tmp_path / "reps.npz"
    save_cache(path, reps, labels, meta)
    loaded, loaded_labels, loaded_meta = load_cache(path)
    assert [r.shape for r in loaded] == [(2, 3), (3, 3)]
    np.testing.assert_array_equal(loaded[1], reps[1])
    np.testing.assert_array_equal(loaded_labels, labels)
    assert loaded_meta == meta


def test_cache_write_is_atomic(tmp_path: Path) -> None:
    """The temp file must not survive, and must not be the payload itself."""
    path = tmp_path / "reps.npz"
    save_cache(path, [np.zeros((1, 2), dtype=np.float16)], np.zeros(1, dtype=np.int64), {})
    assert path.is_file()
    assert list(tmp_path.iterdir()) == [path]


# ---------------------------------------------------------------- head


def test_head_pools_variable_bags() -> None:
    head = ProbeHead(embed_dim=8)
    reps = [torch.randn(4, 8), torch.randn(9, 8), torch.randn(2, 8)]
    assert head(reps).shape == (3, 2)


def test_head_is_permutation_invariant_within_a_bag() -> None:
    head = ProbeHead(embed_dim=8).eval()
    rep = torch.randn(6, 8)
    with torch.no_grad():
        a = head([rep, rep])
        b = head([rep[torch.randperm(6)], rep])
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_pad_bags_marks_padding() -> None:
    bags = [torch.ones(2, 3), torch.ones(4, 3) * 2]
    tokens, mask = pad_bags(bags)
    assert tokens.shape == (2, 4, 3)
    assert mask.tolist() == [[True, True, False, False], [True] * 4]
    assert torch.equal(tokens[0, 2:], torch.zeros(2, 3))


def test_padding_does_not_change_the_pooled_result() -> None:
    """A short night batched next to a long one must pool as if alone."""
    head = ProbeHead(embed_dim=8).eval()
    short = torch.randn(3, 8)
    long = torch.randn(11, 8)
    with torch.no_grad():
        padded = head([short, long])
        alone = head([short, short])
    torch.testing.assert_close(padded[0], alone[0], atol=1e-5, rtol=1e-4)


def test_masked_pool_ignores_padded_values() -> None:
    pool = MILAttentionGating(embed_dim=4)
    real = torch.randn(1, 3, 4)
    with torch.no_grad():
        mask = torch.tensor([[True, True, True, False]])
        padded_zeros = torch.cat([real, torch.zeros(1, 1, 4)], dim=1)
        padded_huge = torch.cat([real, torch.full((1, 1, 4), 1e4)], dim=1)
        a = pool(padded_zeros, mask)
        b = pool(padded_huge, mask)
    torch.testing.assert_close(a, b)


def test_head_learns_a_separable_signal() -> None:
    """The head can fit a signal that is there.

    Optimised with Adam rather than LARS: LARS's 0.001 trust coefficient makes
    per-step progress deliberately tiny, so a short loop says nothing about the
    head. LARS itself is covered by its own unit test below.
    """
    torch.manual_seed(0)
    head = ProbeHead(embed_dim=4, mlp_head=False)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.05)
    positives = [torch.ones(3, 4) + 0.01 * torch.randn(3, 4) for _ in range(16)]
    negatives = [-torch.ones(3, 4) + 0.01 * torch.randn(3, 4) for _ in range(16)]
    batch = positives + negatives
    targets = torch.tensor([1] * 16 + [0] * 16)
    criterion = torch.nn.CrossEntropyLoss()
    first = criterion(head(batch), targets).item()
    for _ in range(100):
        loss = criterion(head(batch), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert loss.item() < first * 0.5
    with torch.no_grad():
        predicted = head(batch).argmax(dim=-1)
    assert torch.equal(predicted, targets)


def test_lars_makes_progress_on_the_head() -> None:
    """LARS moves the head in the right direction, just slowly by design."""
    torch.manual_seed(0)
    head = ProbeHead(embed_dim=4, mlp_head=False)
    optimizer = LARS(head.parameters(), lr=1.0, weight_decay=0.0)
    batch = [torch.ones(3, 4) for _ in range(8)] + [-torch.ones(3, 4) for _ in range(8)]
    targets = torch.tensor([1] * 8 + [0] * 8)
    criterion = torch.nn.CrossEntropyLoss()
    losses = []
    for _ in range(40):
        loss = criterion(head(batch), targets)
        losses.append(loss.item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0]


def test_ema_tracks_then_restores() -> None:
    head = ProbeHead(embed_dim=4, mlp_head=False)
    ema = EMAModel(head, decay=0.5)
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.add_(1.0)
    ema.update(head)
    live = {name: p.detach().clone() for name, p in head.named_parameters()}
    original = ema.swap_in(head)
    assert not torch.equal(dict(head.named_parameters())["pool.V.weight"], live["pool.V.weight"])
    ema.swap_out(head, original)
    for name, parameter in head.named_parameters():
        torch.testing.assert_close(parameter, live[name])


def test_lars_skips_decay_for_low_dim_parameters() -> None:
    weight = torch.nn.Parameter(torch.ones(2, 2))
    bias = torch.nn.Parameter(torch.ones(2))
    optimizer = LARS([weight, bias], lr=1.0, weight_decay=10.0, momentum=0.0)
    weight.grad = torch.zeros_like(weight)
    bias.grad = torch.zeros_like(bias)
    optimizer.step()
    # A zero gradient on a 1-D parameter must leave it untouched despite the
    # large weight decay; the 2-D parameter is decayed (then trust-scaled).
    torch.testing.assert_close(bias, torch.ones(2))
    assert not torch.allclose(weight, torch.ones(2, 2))


def test_schedule_warms_up_then_decays() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=0.0)
    at_zero = adjust_learning_rate(optimizer, 0.0, 0.1, epochs=100, warmup_epochs=10)
    at_peak = adjust_learning_rate(optimizer, 10.0, 0.1, epochs=100, warmup_epochs=10)
    at_end = adjust_learning_rate(optimizer, 100.0, 0.1, epochs=100, warmup_epochs=10)
    assert at_zero == 0.0
    assert at_peak == pytest.approx(0.1)
    assert at_end == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------ auroc


def test_auroc_matches_known_values() -> None:
    """Regression test for the local AUROC: sklearn is not installed here, and
    probe.main was never imported by any test, so this path shipped broken."""
    from b2b_jit.probe.main import roc_auc_score

    # perfectly separable
    assert roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    # perfectly inverted
    assert roc_auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    # all scores tied -> chance
    assert roc_auc_score([0, 1, 0, 1], [0.5] * 4) == pytest.approx(0.5)
    # one swap out of four pairs
    assert roc_auc_score([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4]) == pytest.approx(0.75)


def test_auroc_handles_ties_with_midranks() -> None:
    from b2b_jit.probe.main import roc_auc_score

    # Two positives, two negatives, one positive tied with one negative.
    # Pairwise: (0.1,0.5) win, (0.1,0.9) win, (0.5,0.5) tie=0.5, (0.5,0.9) win
    # -> 3.5/4. A tie must count as half a win, not as a loss.
    assert roc_auc_score([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) == pytest.approx(0.875)


def test_auroc_single_class_is_nan() -> None:
    import math

    from b2b_jit.probe.main import roc_auc_score

    assert math.isnan(roc_auc_score([1, 1, 1], [0.1, 0.2, 0.3]))
    assert math.isnan(roc_auc_score([0, 0, 0], [0.1, 0.2, 0.3]))


def test_probe_main_imports() -> None:
    """The entry point must import; 182 tests passed while it could not."""
    import b2b_jit.probe.main as probe_main

    assert callable(probe_main.main)
    assert len(probe_main.ALL_DISEASES) == 32


# --------------------------------------------------- ground-truth EEG tap


def test_eeg_bag_dataset_shapes_and_grouping(tmp_path: Path) -> None:
    """The eeg_true reference must produce cache-shaped features.

    Exercised here because the eeg_true path shipped twice with a NameError and
    a missing dependency that 180+ passing tests never touched.
    """
    from b2b_jit.probe.dataset import EEGBagDataset

    eeg_dir = tmp_path / "shhs1_new" / "c4_m1_multitaper"
    eeg_dir.mkdir(parents=True)
    path = eeg_dir / "rec.npz"
    rng = np.random.default_rng(0)
    # two full crops of 16 epochs, 32 frequency bins
    np.savez(path, data=rng.standard_normal((32, 32)).astype(np.float32) * 5.0)

    dataset = EEGBagDataset(
        [(path, 1)], [path], ["shhs1"],
        crop_len=16, token_groups=4, freq_bins=32,
    )
    features, label = dataset[0]
    assert label == 1
    # 2 crops x 4 groups = 8 rows, each 2*32 dims (mean then std)
    assert features.shape == (8, 64)
    assert torch.isfinite(features.float()).all()


def test_eeg_bag_features_are_mean_then_std(tmp_path: Path) -> None:
    from b2b_jit.probe.dataset import EEGBagDataset

    eeg_dir = tmp_path / "shhs1_new" / "c4_m1_multitaper"
    eeg_dir.mkdir(parents=True)
    path = eeg_dir / "rec.npz"
    # constant spectrogram -> std half must be exactly zero
    np.savez(path, data=np.full((32, 16), 3.0, dtype=np.float32))

    dataset = EEGBagDataset(
        [(path, 0)], [path], ["shhs1"],
        crop_len=16, token_groups=2, freq_bins=32,
    )
    features, _ = dataset[0]
    assert features.shape == (2, 64)
    torch.testing.assert_close(
        features[:, 32:].float(), torch.zeros(2, 32), atol=1e-3, rtol=0
    )
    assert features[:, :32].float().abs().sum() > 0


def test_eeg_bag_pads_a_short_recording(tmp_path: Path) -> None:
    from b2b_jit.probe.dataset import EEGBagDataset

    eeg_dir = tmp_path / "shhs1_new" / "c4_m1_multitaper"
    eeg_dir.mkdir(parents=True)
    path = eeg_dir / "rec.npz"
    np.savez(path, data=np.zeros((32, 5), dtype=np.float32))
    dataset = EEGBagDataset(
        [(path, 0)], [path], ["shhs1"], crop_len=16, token_groups=4, freq_bins=32
    )
    features, _ = dataset[0]
    assert features.shape == (4, 64)


def test_eeg_bag_rejects_mismatched_parallel_lists(tmp_path: Path) -> None:
    from b2b_jit.probe.dataset import EEGBagDataset

    with pytest.raises(ValueError, match="parallel"):
        EEGBagDataset([(Path("a"), 0)], [], ["shhs1"])


def test_probe_main_names_resolve() -> None:
    """Guard the class of bug that broke eeg_true twice: a name used inside a
    function but never imported at module scope."""
    import b2b_jit.probe.main as m

    for name in ("TrainConfig", "eeg_path_for", "extract_eeg_features",
                 "roc_auc_score", "_ensure_eeg_cache", "resolve_data_root"):
        assert hasattr(m, name), f"probe.main is missing {name}"


def test_label_map_accepts_float_formatted_values(tmp_path: Path) -> None:
    """disease_labels_expanded.csv stores 0.0/1.0; int() rejects those."""
    csv_path = tmp_path / "labels.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "filename", "benzo"])
        writer.writerow(["shhs1", "a", "1.0"])
        writer.writerow(["shhs1", "b", "0.0"])
        writer.writerow(["shhs1", "c", ""])
        writer.writerow(["shhs1", "d", "nan"])
    assert load_label_map(csv_path, "benzo") == {"a": 1, "b": 0}


# --------------------------------------------------- demographic fusion


def test_head_without_demographics_is_unchanged() -> None:
    """demo_dim=0 must be bit-identical to the pre-fusion head, so earlier
    results stay reproducible."""
    from b2b_jit.probe.heads import ProbeHead

    torch.manual_seed(0)
    a = ProbeHead(embed_dim=64)
    torch.manual_seed(0)
    b = ProbeHead(embed_dim=64, demo_dim=0)
    bags = [torch.randn(4, 64), torch.randn(7, 64)]
    a.eval(); b.eval()
    with torch.no_grad():
        torch.testing.assert_close(a(bags), b(bags))
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())


def test_fusion_changes_the_prediction() -> None:
    from b2b_jit.probe.heads import ProbeHead

    head = ProbeHead(embed_dim=64, demo_dim=3).eval()
    bags = [torch.randn(4, 64), torch.randn(4, 64)]
    with torch.no_grad():
        a = head(bags, None, torch.zeros(2, 3))
        b = head(bags, None, torch.ones(2, 3) * 3.0)
    assert not torch.allclose(a, b), "covariates must affect the output"


def test_fusion_guards_mismatched_calls() -> None:
    from b2b_jit.probe.heads import ProbeHead

    bags = [torch.randn(3, 16)]
    with pytest.raises(ValueError, match="no demographics were passed"):
        ProbeHead(embed_dim=16, demo_dim=2)(bags)
    with pytest.raises(ValueError, match="without them"):
        ProbeHead(embed_dim=16)(bags, None, torch.zeros(1, 2))


def test_demographics_are_pooled_per_subject_not_per_token() -> None:
    """Covariates must bypass the MIL attention: a subject's age is not a
    property of one 16-minute segment."""
    from b2b_jit.probe.heads import ProbeHead

    head = ProbeHead(embed_dim=8, demo_dim=2).eval()
    rep = torch.randn(6, 8)
    demo = torch.randn(1, 2)
    with torch.no_grad():
        a = head([rep], None, demo)
        b = head([rep[torch.randperm(6)]], None, demo)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_uid_to_source_id_per_cohort() -> None:
    from b2b_jit.probe.demographics import uid_to_source_id

    assert uid_to_source_id("shhs1", "shhs1-200001") == "200001"
    assert uid_to_source_id("shhs2", "shhs2-200077") == "200077"
    assert uid_to_source_id("mros1", "mros-visit1-aa0001") == "AA0001"
    assert uid_to_source_id("mros2", "mros-visit2-aa0006") == "AA0006"
    assert uid_to_source_id("bwh", "bwh-deadbeef") == "deadbeef"


def test_build_matrix_imputes_without_a_missingness_flag() -> None:
    """A BMI-missing indicator would act as a bwh indicator, and bwh carries
    5x the benzo prevalence -- so missing values get the global mean, and the
    matrix width must not grow."""
    from b2b_jit.probe.demographics import build_matrix

    table = {
        ("shhs1", "1"): {"age": 60.0, "sex": 0.0, "bmi": 25.0},
        ("shhs1", "2"): {"age": 70.0, "sex": 1.0, "bmi": 35.0},
        ("bwh", "h"): {"age": 65.0, "sex": 1.0, "bmi": None},
    }
    matrix, stats = build_matrix(
        table, ["shhs1", "shhs1", "bwh"], ["shhs1-1", "shhs1-2", "bwh-h"]
    )
    assert matrix.shape == (3, 3)
    assert stats["bmi"]["coverage"] == pytest.approx(2 / 3)
    # the imputed row sits at the mean of the observed values, i.e. 0 after z-scoring
    assert matrix[2, 2] == pytest.approx(0.0, abs=1e-6)


def test_build_matrix_normalises_sex_coding() -> None:
    from b2b_jit.probe.demographics import load_demographics

    # cohorts code sex as 1/2 or 0/1; both must land in {0, 1}
    import csv, tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "shhs1-dataset-augmented.csv"
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["nsrrid", "age", "gender", "bmi_s1"])
            w.writerow(["1", "60", "1", "25"])
            w.writerow(["2", "70", "2", "30"])
        table = load_demographics(tmp)
    assert {table[("shhs1", "1")]["sex"], table[("shhs1", "2")]["sex"]} == {0.0, 1.0}
