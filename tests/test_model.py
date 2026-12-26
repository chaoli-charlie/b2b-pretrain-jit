import torch

from b2b_jit.model import Breath2EEGDenoiser, apply_axial_rope, sincos_2d


def small_model(**overrides) -> Breath2EEGDenoiser:
    kwargs = dict(
        freq_bins=64,
        time_bins=32,
        patch_freq=16,
        patch_time=8,
        breath_patch_epochs=2,
        hidden_size=64,
        depth_double=2,
        breath_preamble_depth=1,
        num_heads=2,
        head_dim=16,
        mlp_ratio=2.0,
        pca_channels=8,
        attention_impl="einsum",
    )
    kwargs.update(overrides)
    return Breath2EEGDenoiser(**kwargs)


def batch(model, size=2):
    eeg = torch.randn(size, 1, model.freq_bins, model.time_bins)
    breath = torch.randn(size, 1, model.breath_samples)
    t = torch.rand(size)
    return eeg, t, breath


def test_forward_shape_and_token_counts():
    model = small_model()
    assert model.grid_freq == 4 and model.grid_time == 4
    assert model.breath_seq_len == 16
    assert model.breath_samples == 32 * 30 * 10
    eeg, t, breath = batch(model)
    out = model(eeg, t, breath)
    assert out.shape == eeg.shape
    assert out.dtype == torch.float32


def test_zero_init_head_predicts_zero():
    model = small_model(final_layer_zero=True)
    eeg, t, breath = batch(model)
    assert torch.allclose(model(eeg, t, breath), torch.zeros_like(eeg))


def test_null_token_changes_prediction():
    model = small_model(final_layer_zero=False)
    eeg, t, breath = batch(model)
    keep = torch.ones(eeg.shape[0], dtype=torch.bool)
    conditional = model(eeg, t, breath, keep)
    unconditional = model(eeg, t, breath, ~keep)
    assert not torch.allclose(conditional, unconditional)
    # The dropped branch must ignore the breathing signal entirely.
    other = torch.randn_like(breath)
    assert torch.allclose(
        unconditional, model(eeg, t, other, ~keep), atol=1e-5
    )


def test_timestep_conditioning_is_used():
    model = small_model(final_layer_zero=False)
    eeg, _, breath = batch(model)
    early = model(eeg, torch.full((eeg.shape[0],), 0.1), breath)
    late = model(eeg, torch.full((eeg.shape[0],), 0.9), breath)
    assert not torch.allclose(early, late)


def test_time_conditioning_can_be_disabled():
    model = small_model(final_layer_zero=False, time_conditioning=False)
    eeg, _, breath = batch(model)
    early = model(eeg, torch.full((eeg.shape[0],), 0.1), breath)
    late = model(eeg, torch.full((eeg.shape[0],), 0.9), breath)
    assert torch.allclose(early, late)


def test_unpatchify_inverts_patch_flattening():
    model = small_model()
    grid_f, grid_t = model.grid_freq, model.grid_time
    pf, pt = model.patch_freq, model.patch_time
    target = torch.arange(
        float(grid_f * pf * grid_t * pt), dtype=torch.float32
    ).view(1, 1, grid_f * pf, grid_t * pt)
    patches = (
        target.view(1, 1, grid_f, pf, grid_t, pt)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(1, grid_f * grid_t, pf * pt)
    )
    assert torch.equal(model.unpatchify(patches), target)


def test_axial_rope_is_position_dependent_on_both_axes():
    x = torch.ones(1, 1, 12, 8)
    rotated = apply_axial_rope(x, grid_freq=3, grid_time=4)
    assert rotated.shape == x.shape
    # token (f=0,t=0) is index 0, (f=0,t=1) is index 1, (f=1,t=0) is index 4
    assert not torch.allclose(rotated[0, 0, 0], rotated[0, 0, 1])
    assert not torch.allclose(rotated[0, 0, 0], rotated[0, 0, 4])


def test_sincos_2d_is_unique_per_position():
    table = sincos_2d(32, 4, 6)
    assert table.shape == (24, 32)
    assert torch.unique(table, dim=0).shape[0] == 24


def test_attention_implementations_agree():
    einsum_model = small_model(final_layer_zero=False, attention_impl="einsum")
    sdpa_model = small_model(final_layer_zero=False, attention_impl="sdpa")
    sdpa_model.load_state_dict(einsum_model.state_dict())
    eeg, t, breath = batch(einsum_model)
    with torch.no_grad():
        assert torch.allclose(
            einsum_model(eeg, t, breath), sdpa_model(eeg, t, breath), atol=1e-4
        )
