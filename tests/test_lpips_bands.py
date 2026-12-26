"""Band-balanced LPIPS (SpectrogramLPIPS mode="bands")."""

import pytest
import torch

from b2b_jit.config import TrainConfig
from b2b_jit.perceptual import TRAIN_BANDS, SpectrogramLPIPS

lpips = pytest.importorskip("lpips")


def pair(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(2, 1, 256, 64, generator=g) * 2 - 1
    return x, x.clone()


def test_band_rows_are_the_train_bands_and_disjoint():
    m = SpectrogramLPIPS(mode="bands")
    assert m.band_names == list(TRAIN_BANDS)
    edges = [(r.start, r.stop) for r in m.band_rows]
    assert edges[0] == (4, 32) and edges[-1] == (128, 256)
    assert all(a[1] <= b[0] for a, b in zip(edges, edges[1:]))


def test_identical_images_score_zero_and_a_band_change_is_seen_only_there():
    m = SpectrogramLPIPS(mode="bands").eval()
    x, y = pair()
    assert float(m(x, y)) < 1e-6
    y[:, :, 140:200] = 0.0                       # damage beta only
    per = m.band_distances(x, y)
    assert per[:, -1].min() > 0.01 and per[:, :-1].max() < 1e-4


def test_weights_and_image_fallback():
    x, y = pair(1)
    y[:, :, 40:60] += 0.5
    eq = SpectrogramLPIPS(mode="bands").eval()
    theta_only = SpectrogramLPIPS(mode="bands", band_weights=(0, 1, 0, 0, 0)).eval()
    per = eq.band_distances(x, y).mean(0)
    assert torch.isclose(theta_only(x, y), per[1], atol=1e-5)
    img = SpectrogramLPIPS(mode="image").eval()
    assert torch.isclose(eq(x, y, use_bands=False), img(x, y), atol=1e-6)
    with pytest.raises(ValueError):
        SpectrogramLPIPS(mode="bands", band_weights=(1, 1))


def test_config_validates_band_weights():
    cfg = TrainConfig(); cfg.update_from_mapping(dict(lpips_mode="bands", lpips_band_weights=[1, 2]))
    with pytest.raises(ValueError):
        cfg.resolve()
