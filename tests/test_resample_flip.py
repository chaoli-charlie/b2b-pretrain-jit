"""Breathing polarity flip and label-frequency resampling (ported from charlie)."""

from collections import Counter

import numpy as np
import pandas as pd

from b2b_jit.config import TrainConfig
from b2b_jit.data import DistributedWeightedSampler, build_datasets, make_loader
from b2b_jit.datasets.aligned import BreathEEGSpectrogramDataset
from b2b_jit.datasets.paths import Recording, list_recordings
from b2b_jit.resample import (
    build_sample_weights,
    compute_label_weights,
    hsp_patient_id,
)
from tests.test_data import FREQ_BINS, write_recording
from tests.test_train_integration import make_config


def rec(dataset, uid, tmp_path):
    return Recording(dataset=dataset, uid=uid, breath_dir=tmp_path, eeg_path=tmp_path, stage_path=tmp_path)


# ------------------------------------------------------------------- flip
def flip_dataset(tmp_path, prob, train=True):
    write_recording(tmp_path, "shhs1_new", "a", epochs=20)
    recordings = list_recordings(tmp_path, "shhs1_new", "abdominal", "c4_m1_multitaper")
    return BreathEEGSpectrogramDataset(
        recordings, crop_len=16, freq_bins=FREQ_BINS, train=train, breath_flip_prob=prob
    )


def test_flip_negates_the_training_trace(tmp_path):
    plain = flip_dataset(tmp_path, 0.0, train=False)[0]["breath"]
    flipped = flip_dataset(tmp_path, 1.0, train=False)
    flipped.train = True
    flipped.crop_len = 16
    # same deterministic crop: train=False picks start 0; force it for the flipped one
    out = flipped.__getitem__(0, crop_start=0)["breath"]
    assert np.allclose(out, -plain)


def test_flip_never_touches_validation(tmp_path):
    val = flip_dataset(tmp_path, 1.0, train=False)
    plain = flip_dataset(tmp_path, 0.0, train=False)
    assert np.array_equal(val[0]["breath"], plain[0]["breath"])


# -------------------------------------------------------------- weights
def test_hsp_patient_id_drops_site_and_session():
    assert hsp_patient_id("sub-I0006179014829", "I0006") == "179014829"
    assert hsp_patient_id("sub-I0006179014829-2", "I0006") == "179014829"
    assert hsp_patient_id("sub-S0001111257940", "S0001") == "111257940"


def test_label_weights_follow_charlie():
    weights, t = compute_label_weights(Counter({"rare": 1, "mid": 16, "common": 100}))
    assert t == 16  # median positive count
    assert np.isclose(weights["rare"], 4.0)  # sqrt(16 / 1)
    assert weights["mid"] == 1.0 and weights["common"] == 1.0
    smoothed, _ = compute_label_weights(Counter({"rare": 1, "mid": 16}), t=16, smooth_f0=3)
    assert np.isclose(smoothed["rare"], 2.0)  # sqrt(16 / (1 + 3))


def test_sample_weights_max_over_labels_capped_and_per_cohort(tmp_path):
    nsrr = pd.DataFrame({
        "dataset": ["mesa"] * 5,
        "filename": [f"m{i}" for i in range(5)],
        "rare": [1, 0, 0, 0, 0],
        "common": [1, 1, 1, 1, 0],
    })
    hsp = pd.DataFrame({
        "BDSPPatientID": ["100", "100", "200"],
        "SessionID": [1, 2, 1],
        "dis_x": [0, 1, 0],   # patient 100 positive via session 2
        "med_y": [0, 0, 1],
    })
    nsrr.to_csv(tmp_path / "nsrr.csv", index=False)
    hsp.to_csv(tmp_path / "hsp.csv", index=False)
    recs = [rec("mesa", f"m{i}", tmp_path) for i in range(5)] + [
        rec("I0006", "sub-I0006100", tmp_path),
        rec("I0006", "sub-I0006100-2", tmp_path),  # repeat session, same patient
        rec("I0006", "sub-I0006200", tmp_path),
        rec("I0006", "sub-I0006999", tmp_path),  # no label row
    ]
    weights, stats = build_sample_weights(
        recs, nsrr_csv=str(tmp_path / "nsrr.csv"), hsp_csv=str(tmp_path / "hsp.csv"),
        t=100.0, cap=5.0, verbose=False,
    )
    # m0 carries "rare" (f=1): sqrt(100/1)=10 capped at 5; "common" (f=4) gives 5 too
    assert weights[0] == 5.0
    assert weights[4] == 1.0  # no positive label
    # HSP: dis_x and med_y each f=... counted per recording
    assert weights[5] == weights[6] > 1.0  # both sessions of patient 100 share its labels
    assert weights[8] == 1.0
    assert stats["labelled"] == {"nsrr": 4, "hsp": 3}


# -------------------------------------------------------------- sampler
def test_weighted_sampler_is_disjoint_across_ranks_and_redraws_per_epoch():
    weights = np.ones(1000)
    weights[7] = 200.0
    ranks = [DistributedWeightedSampler(weights, num_replicas=4, rank=r, seed=3) for r in range(4)]
    draws = [list(s) for s in ranks]
    assert all(len(d) == 250 for d in draws)
    merged = sum(draws, [])
    # the four ranks are slices of ONE draw: rank r holds positions r, r+4, ...
    full = DistributedWeightedSampler(weights, num_replicas=1, rank=0, seed=3)
    assert merged == sum((list(full)[r::4] for r in range(4)), [])
    assert Counter(merged)[7] > 100  # heavily weighted index oversampled
    before = list(ranks[0])
    ranks[0].set_epoch(1)
    assert list(ranks[0]) != before


def test_make_loader_uses_the_weighted_sampler(tmp_path):
    cfg = make_config(tmp_path)
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"dataset": ["shhs1"], "filename": ["a"], "x": [1]}).to_csv(labels, index=False)
    cfg.resample_by_label_weight = True
    cfg.resample_nsrr_csv = str(labels)
    cfg.breath_flip_prob = 0.5
    cfg = cfg.resolve()
    train, _ = build_datasets(cfg)
    loader = make_loader(cfg, train, train=True)
    assert isinstance(loader.sampler, DistributedWeightedSampler)
    assert len(loader.sampler) == len(train)
    assert train.datasets[0].breath_flip_prob == 0.5
    batch = next(iter(loader))
    assert batch["breath"].shape[0] == cfg.micro_batch_size
