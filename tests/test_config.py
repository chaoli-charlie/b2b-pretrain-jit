import pytest

from b2b_jit.config import TrainConfig


def test_defaults_resolve(tmp_path):
    cfg = TrainConfig(output_dir=str(tmp_path / "run")).resolve()
    assert cfg.eeg_grid_freq == 8
    assert cfg.eeg_grid_time == 64
    assert cfg.breath_seq_len == 256
    assert cfg.breath_samples == 512 * 300


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        TrainConfig().update_from_mapping({"not_a_field": 1})


@pytest.mark.parametrize(
    "overrides",
    [
        {"crop_len": 100},  # not divisible by eeg_patch_time
        {"freq_bins": 250},  # not divisible by eeg_patch_freq
        {"breath_patch_epochs": 5},  # 512 % 5
        {"attention_impl": "flash"},
        {"amp_dtype": "int8"},
        # fp16 lacks a GradScaler in this loop, so it must be refused, not silently run
        {"amp_dtype": "fp16"},
        {"cond_drop_rate": 1.5},
        {"held_out_datasets": ["not_a_dataset_new"]},
    ],
)
def test_invalid_config_rejected(tmp_path, overrides):
    cfg = TrainConfig(output_dir=str(tmp_path / "run"))
    cfg.update_from_mapping(overrides)
    with pytest.raises(ValueError):
        cfg.resolve()


def test_yaml_roundtrip(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("crop_len: 256\nhidden_size: 128\n", encoding="utf-8")
    cfg = TrainConfig(output_dir=str(tmp_path / "run")).update_from_yaml(path).resolve()
    assert cfg.crop_len == 256
    assert cfg.hidden_size == 128
    assert cfg.breath_seq_len == 128
