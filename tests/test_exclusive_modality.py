"""Exclusive-modality training: one target channel per window, the other hidden."""

import copy

import numpy as np
import torch

from b2b_jit.data import build_datasets, collate, make_loader, spectrogram_target
from b2b_jit.diffusion import training_loss
from b2b_jit.online_eval import generate, run_validation
from b2b_jit.sampling import euler_sample
from b2b_jit.train import build_model, freeze_known_unused_parameters
from tests.test_data import FREQ_BINS
from tests.test_ecg import ECG, write_ecg
from tests.test_train_integration import make_config

T = 16


class Recorder(torch.nn.Module):
    """Pixel-local stand-in model that records its noisy input."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x_t, t, breath, cond_mask):
        self.inputs.append(x_t.detach().clone())
        return 0.5 * x_t


def batch(b=64, ecg_value=100.0, eeg_value=100.0):
    spec = torch.empty(b, 2, FREQ_BINS, T)
    spec[:, 0] = eeg_value
    spec[:, 1] = ecg_value
    return spec, torch.zeros(b, 1, T * 300), torch.ones(b, 2, 1, T)


def test_hidden_channel_carries_no_signal_into_the_input():
    for prob, hidden, shown in ((0.0, 1, 0), (1.0, 0, 1)):
        spec, breath, mask = batch()
        model = Recorder()
        torch.manual_seed(0)
        training_loss(model, spec, breath, valid_mask=mask, exclusive_modality=True,
                      ecg_target_prob=prob, t_lognorm_mu=2.0)  # t ~ 0.9: signal dominates x_t
        x = model.inputs[0]
        # the target channel shows the 100-valued signal; the hidden one is pure noise
        assert x[:, shown].mean() > 50
        assert abs(float(x[:, hidden].mean())) < 0.5


def test_loss_ignores_the_hidden_channel_entirely():
    losses = []
    for ecg_value in (0.0, 100.0):
        spec, breath, mask = batch(ecg_value=ecg_value, eeg_value=0.3)
        torch.manual_seed(0)
        loss, metrics, _ = training_loss(Recorder(), spec, breath, valid_mask=mask,
                                         exclusive_modality=True, ecg_target_prob=0.0)
        losses.append(float(loss))
    assert losses[0] == losses[1]
    assert float(metrics["ecg_target_frac"]) == 0.0


def test_target_follows_what_the_window_has():
    spec, breath, mask = batch(b=8)
    mask[:4, 1] = 0          # windows 0-3 have no ECG -> must target EEG
    mask[4:6, 0] = 0         # windows 4-5 have no EEG -> must target ECG
    torch.manual_seed(0)
    _, metrics, _ = training_loss(Recorder(), spec, breath, valid_mask=mask,
                                  exclusive_modality=True, ecg_target_prob=1.0)
    # with p=1: 0-3 EEG (no ECG), 4-7 ECG
    assert float(metrics["ecg_target_frac"]) == 0.5
    # coverage metrics still describe the data, not the selection
    assert float(metrics["ecg_epoch_kept"]) == 0.5
    assert float(metrics["epoch_kept"]) == 0.75


def test_ecg_weight_still_scales_ecg_windows():
    out = {}
    for w in (1.0, 3.0):
        spec, breath, mask = batch(ecg_value=0.3, eeg_value=0.3)
        torch.manual_seed(0)
        loss, _, _ = training_loss(Recorder(), spec, breath, valid_mask=mask,
                                   exclusive_modality=True, ecg_target_prob=1.0, ecg_weight=w)
        out[w] = float(loss)
    assert np.isclose(out[3.0], 3 * out[1.0], rtol=1e-5)


def test_sampler_holds_channels_at_their_initial_noise():
    model = Recorder()
    noise = torch.randn(2, 2, FREQ_BINS, T) * 2.0
    out = euler_sample(model, torch.zeros(2, 1, T * 300), FREQ_BINS, T, steps=4,
                       initial_noise=noise.clone(), channels=2, hold_channels=(1,))
    for x in model.inputs:
        assert torch.equal(x[:, 1], noise[:, 1])  # model always sees the same pure noise
    assert not torch.equal(model.inputs[-1][:, 0], noise[:, 0])  # target channel evolves
    assert out.shape == noise.shape


def test_exclusive_training_and_validation_end_to_end(tmp_path):
    torch.manual_seed(0)
    cfg = make_config(tmp_path)
    root = tmp_path / "data"
    for dataroot, uids in (("shhs1_new", ("a", "b", "c")), ("shhs2_new", ("v1", "v2"))):
        for uid in uids:
            write_ecg(root, dataroot, uid, epochs=24)
    cfg.ecg_channel = ECG
    cfg.exclusive_modality_training = True
    cfg = cfg.resolve()
    train, val = build_datasets(cfg)
    model = build_model(cfg)
    freeze_known_unused_parameters(model)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    b = collate([train[i] for i in range(len(train))])
    spec, mask = spectrogram_target(b, torch.device("cpu"), cfg.crop_len)
    loss, metrics, _ = training_loss(model, spec, b["breath"], valid_mask=mask,
                                     exclusive_modality=True)
    loss.backward()
    assert torch.isfinite(loss) and "ecg_target_frac" in metrics
    generated = generate(cfg, model, b["breath"], 2, 1.0, None)
    assert generated.shape == spec.shape
    metrics = run_validation(cfg, model, ema, make_loader(cfg, val, train=False),
                             torch.device("cpu"), step=1)
    assert np.isfinite(metrics["val/ema/l1_all"]) and np.isfinite(metrics["val/ema/ecg_l1_db"])
