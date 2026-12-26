"""CPU integration test: everything the training loop does except DDP init.

``train()`` itself requires CUDA (as FRESCO's does), so this test drives the same
sequence -- loader, x-prediction step, optimizer, EMA, checkpoint round-trip,
sample preview, validation metrics -- on synthetic recordings.
"""

import copy

import pytest
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.data import (
    build_datasets,
    check_training_data,
    infinite,
    make_loader,
    valid_mask_from_epochs,
)
from b2b_jit.diffusion import training_loss
from b2b_jit.online_eval import band_slice, run_sample_preview, run_validation
from b2b_jit.train import (
    build_model,
    freeze_known_unused_parameters,
    load_checkpoint,
    save_checkpoint,
)
from b2b_jit.utils import update_ema
from tests.test_data import write_recording


def make_config(tmp_path) -> TrainConfig:
    root = tmp_path / "data"
    for uid in ("a", "b", "c"):
        write_recording(root, "shhs1_new", uid, epochs=24)
    for uid in ("v1", "v2"):
        write_recording(root, "shhs2_new", uid, epochs=24)
    cfg = TrainConfig(
        output_dir=str(tmp_path / "run"),
        data_root=str(root),
        dataroot="shhs1_new",
        val_dataroot="shhs2_new",
        crop_len=16,
        freq_bins=8,
        eeg_patch_freq=4,
        eeg_patch_time=8,
        breath_patch_epochs=2,
        hidden_size=32,
        depth_double=2,
        breath_preamble_depth=1,
        num_heads=2,
        head_dim=16,
        mlp_ratio=2.0,
        pca_channels=8,
        attention_impl="einsum",
        final_layer_zero=False,
        micro_batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        num_steps=3,
        warmup_steps=1,
        sample_count=1,
        sample_sampling_steps=2,
        eval_batches=1,
        eval_sampling_steps=2,
        wandb_enabled=False,
    )
    return cfg.resolve()


def test_training_step_checkpoint_preview_and_validation(tmp_path):
    torch.manual_seed(0)
    cfg = make_config(tmp_path)
    check_training_data(cfg)
    train_dataset, val_dataset = build_datasets(cfg)
    assert len(train_dataset) == 3 and len(val_dataset) == 2

    device = torch.device("cpu")
    model = build_model(cfg).to(device)
    frozen = freeze_known_unused_parameters(model)
    assert frozen, "the final breathing stream should be frozen for DDP"
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-3
    )

    loader = make_loader(cfg, train_dataset, train=True)
    iterator = infinite(loader)
    losses = []
    for _ in range(cfg.num_steps):
        batch = next(iterator)
        eeg = batch["eeg"].to(device)
        breath = batch["breath"].to(device)
        mask = valid_mask_from_epochs(batch["valid_epochs"].to(device), cfg.crop_len)
        loss, metrics, prediction = training_loss(
            model,
            eeg,
            breath,
            valid_mask=mask,
            cond_drop_rate=cfg.cond_drop_rate,
            noise_scale=cfg.noise_scale,
        )
        assert prediction.shape == eeg.shape
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        update_ema(ema_model, model, cfg.ema_decay)
        losses.append(float(loss))
    assert all(torch.isfinite(torch.tensor(value)) for value in losses)
    assert set(metrics) >= {"loss", "x0_l1"}

    save_checkpoint(cfg, model, ema_model, optimizer, cfg.num_steps)
    reloaded = build_model(cfg).to(device)
    freeze_known_unused_parameters(reloaded)
    reloaded_ema = copy.deepcopy(reloaded)
    step, optimizer_state = load_checkpoint(cfg, reloaded, reloaded_ema, device)
    assert step == cfg.num_steps
    assert optimizer_state is not None
    for (name, saved), (_, loaded) in zip(
        model.state_dict().items(), reloaded.state_dict().items()
    ):
        assert torch.equal(saved, loaded), name

    preview, ema_preview = run_sample_preview(
        cfg, model, ema_model, eeg, breath, device, step=cfg.num_steps
    )
    assert preview is not None and preview.is_file()
    assert ema_preview is not None and ema_preview.is_file()

    val_loader = make_loader(cfg, val_dataset, train=False)
    reduced = run_validation(
        cfg, model, ema_model, val_loader, device, step=cfg.num_steps
    )
    assert "val/model/l1_db" in reduced and "val/ema/mse" in reduced
    # per-band L1 in b2b's units, for direct comparison with its test_fold_metrics
    for band in ("delta", "theta", "alpha", "sigma", "beta"):
        assert f"val/model/l1_{band}" in reduced, band
        assert f"val/ema/l1_{band}" in reduced, band
    assert "val/model/l1_all" in reduced
    # l1_db is l1_all scaled to dB; the ratio must hold
    assert reduced["val/model/l1_db"] == pytest.approx(
        reduced["val/model/l1_all"] * 25.0, rel=1e-4
    )
    # validation must also render held-out previews, not just numbers
    val_previews = sorted((tmp_path / "run" / "samples").glob("val_sample*.png"))
    assert len(val_previews) == 2, [p.name for p in val_previews]
    assert all(p.stat().st_size > 0 for p in val_previews)
    assert reduced["val/model/l1_db"] > 0
    for band in ("delta", "theta", "alpha", "sigma", "beta"):
        key = f"val/model/corr_{band}"
        assert key in reduced
        assert -1.001 <= reduced[key] <= 1.001


def test_eval_batches_zero_scores_the_whole_validation_set(tmp_path):
    """eval_batches=0 must mean "full pass", not "score nothing"."""
    import torch

    cfg = make_config(tmp_path)
    cfg.update_from_mapping({"eval_batches": 0})
    cfg.resolve()
    _, val_dataset = build_datasets(cfg)
    device = torch.device("cpu")
    model = build_model(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    loader = make_loader(cfg, val_dataset, train=False)
    seen = {"batches": 0}
    original = loader.__iter__

    class Counting:
        def __init__(self, inner):
            self.inner = inner

        def __iter__(self):
            for batch in self.inner:
                seen["batches"] += 1
                yield batch

    reduced = run_validation(cfg, model, ema, Counting(loader), device, step=1)
    expected = -(-len(val_dataset) // cfg.micro_batch_size)
    assert seen["batches"] == expected, (seen["batches"], expected)
    assert "val/model/l1_db" in reduced


def test_band_slices_cover_the_spectrum():
    assert band_slice("delta", 256) == slice(4, 32)
    assert band_slice("beta", 256) == slice(128, 256)
    assert band_slice("alpha", 64) == slice(16, 24)
