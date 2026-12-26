"""ECG scalogram as a second generation target ([EEG, ECG] channels)."""

import copy

import numpy as np
import torch

from b2b_jit.data import build_datasets, collate, spectrogram_target
from b2b_jit.datasets.aligned import PAD_VALUE, BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import list_recordings
from b2b_jit.datasets.signal import (
    ECG_DB_MAX,
    ECG_DB_MIN,
    denormalize_ecg_scalogram,
    ecg_quality_mask,
    normalize_ecg_scalogram,
)
from b2b_jit.diffusion import training_loss
from b2b_jit.online_eval import run_sample_preview, run_validation
from b2b_jit.train import build_model, freeze_known_unused_parameters
from tests.test_data import FREQ_BINS, write_recording
from tests.test_train_integration import make_config

ECG = "ecg_scalograms"


def write_ecg(root, dataroot, uid, epochs, start=None, freq_bins=FREQ_BINS, fill=None):
    """An ECG cache file; column c holds dB value -30 + c (or ``fill``)."""
    (root / dataroot / ECG).mkdir(parents=True, exist_ok=True)
    columns = np.arange(epochs, dtype=np.float32) - 30.0 if fill is None else np.full(epochs, fill)
    data = np.broadcast_to(columns, (freq_bins, epochs)).astype(np.float16)
    extra = {} if start is None else {"cached_start_epoch": np.int32(start)}
    np.savez(root / dataroot / ECG / f"{uid}.npz", data=data, fs=np.float32(128.0), **extra)


def ecg_dataset(root, crop_len, **kwargs):
    recordings = list_recordings(
        root, "shhs1_new", "abdominal", "c4_m1_multitaper", ecg_channel=ECG
    )
    return BreathEEGSpectrogramDataset(
        recordings, crop_len=crop_len, freq_bins=FREQ_BINS, train=False,
        load_ecg=True, **kwargs,
    )


def test_normalize_clips_to_range_and_inverts():
    spec = np.array([[-80.0, ECG_DB_MIN, -10.0, ECG_DB_MAX, 50.0]], dtype=np.float32)
    out = normalize_ecg_scalogram(spec)
    assert np.allclose(out, [[-1.0, -1.0, 0.0, 1.0, 1.0]])
    assert np.allclose(denormalize_ecg_scalogram(out[:, 1:4]), spec[:, 1:4])


def test_quality_mask_flags_flat_lead():
    spec = np.full((FREQ_BINS, 3), -10.0, dtype=np.float32)
    spec[:, 1] = -60.0  # the chat1/chat3 floor
    assert ecg_quality_mask(spec).tolist() == [True, False, True]


def test_ecg_aligned_on_the_epoch_grid(tmp_path):
    write_recording(tmp_path, "shhs1_new", "rec-1", epochs=20)
    write_ecg(tmp_path, "shhs1_new", "rec-1", epochs=20)
    item = ecg_dataset(tmp_path, crop_len=8).__getitem__(0, crop_start=4)
    assert item["ecg"].shape == (1, FREQ_BINS, 8)
    # column c of the window is absolute epoch 4 + c, i.e. -26 + c dB
    expected = normalize_ecg_scalogram(np.arange(4, 12, dtype=np.float32)[None] - 30.0)
    assert np.allclose(item["ecg"][0, 0], expected[0], atol=1e-3)
    assert item["ecg_mask"].all()


def test_cropped_cache_is_offset_by_cached_start_epoch(tmp_path):
    """mros2: the cache holds epochs [start, start + n) of a longer night."""
    write_recording(tmp_path, "shhs1_new", "rec-1", epochs=20)
    write_ecg(tmp_path, "shhs1_new", "rec-1", epochs=10, start=6)
    item = ecg_dataset(tmp_path, crop_len=20)[0]
    mask = item["ecg_mask"]
    assert not mask[:6].any() and mask[6:16].all() and not mask[16:].any()
    assert np.allclose(item["ecg"][0, :, :6], PAD_VALUE)
    # epoch 6 is the cache's column 0 (-30 dB)
    assert np.allclose(item["ecg"][0, 0, 6], normalize_ecg_scalogram(np.array([[-30.0]]))[0, 0])


def test_extra_trailing_ecg_epoch_is_trimmed(tmp_path):
    """wsc: the ECG cache runs one epoch past the EEG."""
    write_recording(tmp_path, "shhs1_new", "rec-1", epochs=12)
    write_ecg(tmp_path, "shhs1_new", "rec-1", epochs=13)
    item = ecg_dataset(tmp_path, crop_len=16)[0]
    assert int(item["valid_epochs"]) == 12
    assert item["ecg_mask"][:12].all() and not item["ecg_mask"][12:].any()


def test_missing_ecg_is_padding_and_unsupervised(tmp_path):
    write_recording(tmp_path, "shhs1_new", "rec-1", epochs=20)
    dataset = ecg_dataset(tmp_path, crop_len=8)
    assert dataset.recordings[0].ecg_path is None
    item = dataset[0]
    assert np.allclose(item["ecg"], PAD_VALUE) and not item["ecg_mask"].any()
    # EEG is unaffected
    assert int(item["valid_epochs"]) == 8


def test_spectrogram_target_masks_each_channel(tmp_path):
    write_recording(tmp_path, "shhs1_new", "rec-1", epochs=6)
    write_ecg(tmp_path, "shhs1_new", "rec-1", epochs=6, start=2)
    batch = collate([ecg_dataset(tmp_path, crop_len=8)[0]])
    spec, mask = spectrogram_target(batch, torch.device("cpu"), crop_len=8)
    assert spec.shape == (1, 2, FREQ_BINS, 8) and mask.shape == (1, 2, 1, 8)
    assert mask[0, 0, 0].tolist() == [1] * 6 + [0] * 2  # EEG: padding only
    assert mask[0, 1, 0].tolist() == [0, 0] + [1] * 4 + [0] * 2


def test_masked_ecg_does_not_affect_the_loss():
    # A pixel-local stand-in model: with the real transformer, masked pixels
    # still reach every prediction through x_t and attention, exactly as EEG
    # padding does, so only the loss arithmetic can be isolated this way.
    def model(x_t, t, breath, cond_mask):
        return 0.5 * x_t

    spec = torch.randn(2, 2, FREQ_BINS, 16).clamp(-1, 1)
    breath = torch.zeros(2, 1, 16 * 300)
    mask = torch.ones(2, 2, 1, 16)
    mask[:, 1, :, 8:] = 0
    losses = []
    for fill in (0.0, 100.0):
        altered = spec.clone()
        altered[:, 1, :, 8:] = fill
        torch.manual_seed(0)
        loss, metrics, _ = training_loss(model, altered, breath, valid_mask=mask)
        losses.append(float(loss))
    assert losses[0] == losses[1]
    assert {"loss_eeg", "loss_ecg", "x0_l1_ecg", "ecg_epoch_kept"} <= set(metrics)


def test_ecg_weight_scales_only_the_ecg_channel():
    def model(x_t, t, breath, cond_mask):
        return 0.5 * x_t

    spec = torch.randn(2, 2, FREQ_BINS, 16).clamp(-1, 1)
    breath = torch.zeros(2, 1, 16 * 300)
    mask = torch.ones(2, 2, 1, 16)
    results = {}
    for weight in (0.0, 1.0):
        torch.manual_seed(0)
        loss, metrics, _ = training_loss(
            model, spec, breath, valid_mask=mask, ecg_weight=weight
        )
        results[weight] = (float(loss), metrics)
    # weight 0 -> the loss is the EEG channel's alone
    assert np.isclose(results[0.0][0], float(results[0.0][1]["loss_eeg"]), rtol=1e-5)
    # weight 1 -> equal per-pixel weighting of both channels
    both = (float(results[1.0][1]["loss_eeg"]) + float(results[1.0][1]["loss_ecg"])) / 2
    assert np.isclose(results[1.0][0], both, rtol=1e-5)


def test_two_channel_training_validation_and_preview(tmp_path):
    torch.manual_seed(0)
    cfg = make_config(tmp_path)
    root = tmp_path / "data"
    for dataroot, uids in (("shhs1_new", ("a", "b")), ("shhs2_new", ("v1",))):
        for uid in uids:  # shhs1 "c" and shhs2 "v2" deliberately have no ECG
            write_ecg(root, dataroot, uid, epochs=24)
    cfg.ecg_channel = ECG
    cfg = cfg.resolve()
    assert cfg.spec_channels == 2

    train_dataset, val_dataset = build_datasets(cfg)
    device = torch.device("cpu")
    model = build_model(cfg)
    freeze_known_unused_parameters(model)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    batch = collate([train_dataset[i] for i in range(len(train_dataset))])
    spec, mask = spectrogram_target(batch, device, cfg.crop_len)
    breath = batch["breath"]
    loss, _, _ = training_loss(model, spec, breath, valid_mask=mask, ecg_weight=0.5)
    loss.backward()
    assert torch.isfinite(loss)

    from b2b_jit.data import make_loader

    metrics = run_validation(
        cfg, model, ema_model, make_loader(cfg, val_dataset, train=False), device, step=1
    )
    for tag in ("model", "ema"):
        assert f"val/{tag}/l1_all" in metrics  # EEG keys unchanged
        assert np.isfinite(metrics[f"val/{tag}/ecg_l1_db"])
        # one of the two validation windows has ECG
        assert metrics[f"val/{tag}/ecg_windows"] == 0.5
    preview, _ = run_sample_preview(cfg, model, ema_model, spec, breath, device, step=1)
    assert preview is not None and preview.is_file()


class _FakeLPIPS(torch.nn.Module):
    """Records which channel LPIPS was called on; distance = mean |a - b|."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, pred, target, weights=None):
        self.calls.append((pred.shape[1], float((target - 0).abs().mean())))
        d = (pred - target).abs().mean(dim=(1, 2, 3))
        return d.mean() if weights is None else (d * weights).mean()


def _local_model(x_t, t, breath, cond_mask):
    return 0.5 * x_t


def test_lpips_is_applied_to_ecg_separately():
    torch.manual_seed(0)
    spec = torch.randn(2, 2, FREQ_BINS, 16).clamp(-1, 1)
    spec[:, 1] = 0.25  # distinguishable ECG target
    breath = torch.zeros(2, 1, 16 * 300)
    mask = torch.ones(2, 2, 1, 16)
    fake = _FakeLPIPS()
    _, metrics, _ = training_loss(_local_model, spec, breath, valid_mask=mask,
                                  perceptual=fake, perceptual_weight=0.05)
    assert len(fake.calls) == 2  # EEG, then ECG
    assert {"loss_lpips", "loss_lpips_ecg", "loss_lpips_ecg_weighted"} <= set(metrics)
    assert np.isclose(fake.calls[1][1], 0.25)  # second call saw the ECG channel


def test_ecg_lpips_weight_zero_and_masked_windows():
    spec = torch.randn(2, 2, FREQ_BINS, 16).clamp(-1, 1)
    breath = torch.zeros(2, 1, 16 * 300)
    mask = torch.ones(2, 2, 1, 16)
    fake = _FakeLPIPS()
    _, metrics, _ = training_loss(_local_model, spec, breath, valid_mask=mask, perceptual=fake,
                                  perceptual_weight=0.05, ecg_perceptual_weight=0.0)
    assert len(fake.calls) == 1 and "loss_lpips_ecg" not in metrics
    # no window has fully valid ECG -> ECG LPIPS skipped, EEG LPIPS still runs
    mask[:, 1, :, 3] = 0
    fake = _FakeLPIPS()
    _, metrics, _ = training_loss(_local_model, spec, breath, valid_mask=mask, perceptual=fake,
                                  perceptual_weight=0.05)
    assert len(fake.calls) == 1 and "loss_lpips_ecg" not in metrics
