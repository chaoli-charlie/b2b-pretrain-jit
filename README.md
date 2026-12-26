# b2b-pretrain-jit

Generate sleep EEG from a breathing signal with an **x-prediction diffusion
transformer**.

This is `b2b-pretrain-charlie` (breathing → EEG, masked autoregressive over VQGAN
tokens) rebuilt on the training recipe of `fresco` (text → image, x-prediction
flow matching in pixel space). The task, the data pipeline and the signal
preprocessing come from the former; the objective, the architecture and the
training loop come from the latter.

```
breathing (10 Hz, 1-D)  ──► conditioning tokens ─┐
                                                 ├─► double-stream transformer ─► pred_x0
noised EEG spectrogram  ──► patch tokens ────────┘        (x-prediction)
```

## What changed relative to b2b-pretrain-charlie

| | `b2b-pretrain-charlie` | `b2b-pretrain-jit` |
|---|---|---|
| EEG representation | VQGAN token indices (8192-entry codebook), cached to `*_tokens/*.npz` | the multitaper spectrogram itself, `[1, 256, crop_len]` in `[-1, 1]` |
| Objective | masked autoregressive cross-entropy over tokens (MAGE) | x-prediction flow matching, velocity-space MSE |
| Tokenizer | pretrained VQGAN encoder + decoder required | none — the model works directly on the spectrogram |
| Sampling | iterative token unmasking | Euler solver over the flow, 32 steps by default |
| Guidance | breathing masking / `uncond_step` | classifier-free guidance via a learned null breathing token |
| Encoder layout | separate BR and EEG stacks + shared decoder | breathing preamble + joint-attention double-stream blocks |

Unchanged, deliberately: the 30-second epoch grid, the per-dataset spectrogram
alignment statistics, the motion-normalised breathing preprocessing, the
held-out fold format (`--var_split allds/0`) and the on-disk data layout
(`<root>/<dataset>_new/{abdominal,c4_m1_multitaper,stage}/<uid>.npz`).

## What changed relative to fresco

* The "image" is a 1-channel, rectangular spectrogram (256 frequency bins ×
  `crop_len` epochs), so patch embedding, sin-cos position table and RoPE are
  axial over a non-square (frequency, time) grid rather than square.
* The condition is the raw breathing trace, embedded by a strided `Conv1d`
  (the `BBEncoder` of b2b: one token per `breath_patch_epochs` epochs) instead
  of FLAN-T5 embeddings. Condition dropout swaps breathing tokens for a learned
  null token, which is what the zeroed text attention mask does in FRESCO.
* Timestep conditioning is actually applied. FRESCO builds `t_embed`/
  `pooled_embed`, discards the result and freezes those parameters; here the
  timestep embedding is added to both token streams (`time_conditioning: true`,
  set it to `false` to reproduce FRESCO's time-free behaviour).
* Loss and metrics ignore zero-padded epochs from short recordings
  (`mask_padded_loss`).
* Online evaluation replaces MS-COCO FID with paired metrics against the true
  spectrogram: masked L1 in dB and per-band (delta/theta/alpha/sigma/beta)
  correlation of power over time.
* Depth is 10 double-stream blocks, not fresco's 17, so the model matches the
  size of the MAGE model it replaces: 151.8 M trainable vs 150.6 M for
  `decoupled_nc_cls4_v1`. A double-stream block carries roughly twice a
  single-stream block's parameters at the same width, so 10 here corresponds
  to b2b's 24 (8 BR encoder + 8 EEG encoder + 8 decoder).
* No perceptual/REPA/aesthetic branches — the whole `perceptual.py` stack is
  dropped.

## Geometry

At the defaults (`crop_len: 512`, one 30-second epoch per spectrogram column):

| | value |
|---|---|
| window | 512 epochs = 4 h 16 min |
| EEG spectrogram | `[1, 256, 512]`, patch `(32, 8)` → 8 × 64 = **512 tokens** |
| breathing | 153 600 samples at 10 Hz, patch 600 samples (60 s) → **256 tokens** |

The EEG token grid intentionally matches the VQGAN latent grid the MAGE model
used, so window sizes, batch sizes and step counts transfer between the two
codebases.

## Install

```bash
conda create -n b2b-jit python=3.11 -y && conda activate b2b-jit
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

## Train

```bash
# single dataset, 4 GPUs on one node
NPROC_PER_NODE=4 scripts/train_shhs1.sh

# all datasets, official fold 0 held out
CONFIG=configs/pretrain_all.yaml NPROC_PER_NODE=4 scripts/train_shhs1.sh

# any field can be overridden from the command line
python -m b2b_jit.train --config configs/pretrain_shhs1.yaml \
  --set crop_len=256 --set micro_batch_size=16 --no-wandb
```

Training is step-based with linear warmup to a constant learning rate, bf16
autocast, EMA weights, and automatic resume from the newest checkpoint in
`output_dir`. Checkpoints, sample previews (`samples/sample_*.png`) and the
JSON log stream all land under `output_dir`.

`configs/smoke.yaml` runs 20 steps with a small model — use it to validate a
new environment or data mount:

```bash
sbatch scripts/engaging_smoke.sh
```

## Layout

```
b2b_jit/
  config.py       TrainConfig (YAML + --set overrides), dataset registry
  model.py        Breath2EEGDenoiser: patch embeddings, axial RoPE, double-stream blocks
  diffusion.py    x-prediction training step
  sampling.py     Euler flow-matching sampler with classifier-free guidance
  data.py         dataset assembly, collate, loaders, endless iterator
  datasets/
    paths.py      data-root resolution, recording discovery, fold handling
    signal.py     breathing motion normalisation, spectrogram alignment/scaling
    aligned.py    paired breathing / EEG windows
  online_eval.py  sample previews, paired validation metrics
  train.py        DDP training loop, checkpointing, logging
  probe/
    dataset.py    breathing-only nights + disease labels, fold resolution
    encoder.py    frozen denoiser with selectable representation taps
    extract.py    one extraction pass per checkpoint, cached for every label
    heads.py      masked attention-MIL pooling, whitened MLP head, EMA
    optim.py      LARS + cosine schedule (b2b's probe recipe)
    main.py       per-disease AUROC sweep
configs/          pretrain_shhs1, pretrain_all (fold 0 held out), smoke
scripts/          torchrun launcher, Slurm smoke job, downstream probe runner
tests/            CPU tests: config, model, diffusion, data, probe, integration
```

## Downstream probe

Spectrogram fidelity is not the goal; breathing representations that carry
clinical signal are. `b2b_jit.probe` scores a frozen checkpoint the same way
b2b-pretrain-charlie's `v7_recipe_all_diseases` scores its own encoder — same
label CSV, same fold files, same breathing preprocessing, attention-MIL pooling
over a whole night, BN-whitened 2-layer MLP head, LARS at blr 0.1, weight decay
1e-4, 75 epochs with 10 warmup, EMA 0.995 for the reported number — so
per-disease AUROC is directly comparable.

```bash
CKPT=/orcd/data/dinaktbi/001/b2b/output_dir/<run>/checkpoints/checkpoint_054400.pt \
GPU=0 \
bash scripts/probe_allds_hsp_fold0_mlp_firststage_alllabels.sh
```

A diffusion denoiser has no breathing-only forward pass, so the representation
has to be named rather than assumed. `--tap` selects one:

| tap | what it is | depth over breathing |
| --- | --- | --- |
| `preamble` | breathing tokens after the breath-only blocks | `breath_preamble_depth` |
| `joint_breath` (default) | breathing tokens after the double-stream blocks, EEG stream fed pure noise at `t=0` | `breath_preamble_depth + depth_double` |
| `joint_eeg` | the EEG token stream at the same point | same |
| `spec` | the generated spectrogram, summarised as per-frequency mean and std over time | full sampling loop |

No tap needs ground-truth EEG: `t=0` with pure noise is exactly what the
sampler starts from at inference.

Extraction is the expensive half and does not depend on the label, so it runs
once per (checkpoint, tap) and is cached; the 32-label sweep then trains only
small heads. `--token-groups` sets how many tokens per crop survive into the
cache (16 by default, mean-pooled from consecutive tokens), which keeps the
within-night structure the MIL attention pools over while keeping the cache in
memory.

`--var-split` must name the fold the checkpoint was pretrained with (`allds/0`
for every run in `configs/`). Probing on a different fold puts subjects from the
checkpoint's own pretraining set into the probe's validation set.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Everything runs on CPU with synthetic recordings; no GPU and no data mount
needed. The integration test drives the full sequence the training loop
performs — loader, x-prediction step, optimizer, EMA, checkpoint round-trip,
preview rendering, validation metrics — short of the DDP/CUDA initialisation.

`tests/test_preprocessing_parity.py` pins the breathing and spectrogram
preprocessing to golden values taken from `b2b-pretrain-charlie`'s own
implementation, and the two were verified bit-for-bit identical on shared
inputs. Note that `signal_normalize` mutates its argument in place and
`detect_motion_iterative` depends on that side effect: "cleaning it up" shifts
the breathing signal by O(1) in clipped units without erroring, which is why
the parity test exists.
