# Potential bugs to fix

Findings from a read-through of `b2b_jit/` (2026-09-27). None of these crash;
they degrade sample quality or bias metrics silently. Ordered by expected impact, except the #0 family (data issues, found later),
which outranks all of them.

| # | Issue | Where | Severity | Needs retrain? |
|---|---|---|---|---|
| 0 | HSP breathing runs 25/24 (or ~1.008) slow vs EEG/ECG/stages | HSP `extract_psg.py`; mitigated in `datasets/aligned.py` | **Critical** | Yes |
| 0b | S0001 512 Hz-source EEG carries an aliased 8 Hz power-line peak | HSP `extract_psg.py` | Medium | Yes (regenerate EEG) |
| 0c | ~460 I0006 "nights" are daytime nap tests (MSLT/MWT), mostly zeros | I0006 source data | Low here (no breathing → never loaded) | No |
| 0d | Some p18c / stages nights sit ~14 dB low (the `std > 50 → /5` hack) | `b2b-pretrain/utils_spec.compute_multitaper_spec` | Medium | Yes (or fix in place) |
| 0e | EEG 28-32 Hz roll-off differs by pipeline (HSP, bwh vs most NSRR) | spectrogram pipelines | Low-Medium | Yes (or down-weight bins) |
| 0f | Empty stage files (388 in I0006) crashed the loader | `datasets/aligned.py` | **Fixed** | No |
| 1 | No usable timing link between breathing and EEG tokens in joint attention | `model.py` | High | Yes |
| 2 | Sampler's last step stops short of the prediction at >20 steps | `sampling.py` | Medium | No |
| 3 | Training previews ignore the breathing artifact mask | `online_eval.py` | Low | No |
| 4 | Validation metrics averaged per batch, with DDP-padded duplicates | `online_eval.py`, `data.py` | Low | No |
| 5 | Resume restarts the current data pass from its beginning | `train.py` | Low | No |

---

## 0. HSP breathing is on the wrong time base

**Where:** `_master_resample` in
`/orcd/data/dinaktbi/001/2026/HSP/HSP/data/chaoli/extract_psg.py` (lines 62-73),
launched by `~/b2b-pretrain/scripts/{extract_psg_resumable,rerun_psg_extraction}.sh`.
The same loop is copied into `extract_I0002.py` (line 81) and
`edf_process3.py` (lines 62, 117) in that folder. Mitigated in
`b2b_jit/datasets/aligned.py` (`breath_timebase_fix`).

**Root cause.** To reach 10 Hz the resampler decimates by 4 in a loop and
tracks the rate with integer division, `fs_original = fs_original // 4`. When a
rate is not divisible by 4 the remainder is dropped, so the final
`resample_poly` converts from a rate lower than the true one:

| Source | Chain (true → assumed) | Output really sampled at |
|---|---|---|
| 200 Hz | 200 → 50 → 12.5 → **12** → ×5/6 | 10.417 Hz |
| 250 Hz | 250 → 62.5 → **62** → 15.625 → **15** → ×2/3 | 10.417 Hz |
| 1000 Hz | 1000 → 250 → 62.5 → **62** → … | 10.417 Hz |
| 500 Hz | 500 → 125 → 31.25 → **31** → ×10/31 | 10.081 Hz |
| 512 Hz | 512 → 128 → 32 → ×5/16 | 10.000 Hz (exact) |

A verbatim copy of the function reproduces these ratios exactly, and they match
the data site by site. EEG (64 Hz) is exact from every source rate, since its
path never drops a remainder. ECG is not written by this script.

**Upstream fix.** Replace the loop with one exact polyphase resample, which
also fixes #0b:

```python
def _master_resample(data, fs_original, fs_target):
    if fs_original == fs_target:
        return data
    g = math.gcd(int(fs_original), int(fs_target))
    return resample_poly(data, up=fs_target // g, down=fs_original // g)
```

**What's wrong.** On most I0002, I0006 and S0001 nights, every 10 Hz
respiratory-group channel (abdominal, chest, SpO2 alike) is longer than the
EEG, ECG and hypnogram of the same night by a constant factor. The files are
labelled 10 Hz but were resampled with the wrong source rate. The raw `c4_m1`
(64 Hz) and `ecg` (128 Hz) durations match the multitaper EEG exactly, so it is
the respiratory group that is off.

| `native_fs` (psg_sessions_manifest.csv) | breathing / EEG length |
|---|---|
| 200, 250, 1000 Hz | 25/24 = 1.0417 |
| 500 Hz (I0002) | ~1.008 |
| 512 Hz (S0001) | 1.000 |

Prevalence (300 sampled per site): I0006 100%, I0002 ~99%, S0001 76%;
I0003, I0004 and the NSRR cohorts I sampled (shhs1, mesa, nchsdb, stages, bwh) are unaffected. That is roughly
45k of the ~97k training nights in the `allds_w_hsp_4fold_v3/0` fold.

**Why it matters.** The loader trims breathing to the EEG length, which hides
the mismatch: breathing drifts progressively late, 0 at lights-off to
~40 epochs (20 min) after 8 h at 25/24. Most windows pair EEG with breathing
from a different part of the night. The breathing-only probe needs no
alignment, but sees respiratory rates ~4% low on these sites.

**Evidence.** Movement/arousal markers (breathing amplitude, EEG 16-32 Hz
power, ECG 10-40 Hz power) cross-correlated per third of the night:

- EEG↔ECG peaks at lag 0 on 47/48 nights, all cohorts.
- Breathing↔EEG peaks at lag 0 on NSRR, but drifts on the stretched HSP nights
  (e.g. thirds `[-10, -15, -30]` epochs).
- Rescaling breathing to the EEG length gives `[0, 0, 0]` and raises the
  whole-night r from ~0 to 0.2-0.5. Rescaling an unaffected night breaks it.
- Scripts: `scripts/data_audit/lag_check.py` (cross-modal lags per dataset),
  `scripts/data_audit/drift_check.py` (per-third drift, rescaling, prevalence).

**Mitigation (done).** `breath_timebase_fix: true` resamples a breathing trace
onto the EEG's time base when their lengths differ by more than
`breath_timebase_tol` (0.3%) and at most `breath_timebase_max` (6%). Off by
default so existing configs and resumed runs are unchanged; on in
`configs/pretrain_hsp_masked_lpips_corr_patch256_ecg.yaml`. Tests:
`tests/test_timebase.py`.

**Still to do.**

- Apply the upstream fix in all three scripts and regenerate chest, abdominal
  and SpO2 for I0002, I0006 and S0001; the loader fix is a correction, not
  the source of truth. After regeneration it becomes a no-op (lengths agree).
- `b2b_jit/probe/dataset.py` loads breathing on its own path, without the fix.
- One corrected I0002 night (`sub-I0002150036160`) still peaks at lag 30 in its
  first third; likely a weak marker there, not yet confirmed.
- Runs trained on the HSP fold so far learned partly from misaligned pairs.

---

## 0b. Aliased power-line peak in S0001 512 Hz-source EEG

**Where:** the same `_master_resample` loop as #0.

**What's wrong.** Before each `[::4]` the loop's only anti-alias filter is a
3-tap FIR, which attenuates the band it should remove by just 0.3-2.5 dB.
Energy between the new Nyquist and the source Nyquist folds into the low
frequencies. EEG takes this path only from 500, 512 and 1000 Hz sources
(200 and 250 Hz go straight to `resample_poly`, whose filter is adequate).
Predicted folds of the 60 Hz line harmonics into the 0-32 Hz multitaper range:

| Source | 120 Hz lands at | 240 Hz lands at |
|---|---|---|
| 500 Hz (I0002) | 5 Hz | 10 Hz |
| 512 Hz (S0001) | 8 Hz | 16 Hz |
| 1000 Hz (I0006) | out of band | 10 Hz (and 480 Hz → 20 Hz) |

**Evidence.** Median multitaper spectrum per night, minus its ±1 Hz running
median (keeps narrow lines, removes 1/f), 40 nights per group, compared
within site against 200 Hz sessions:

| Site / source | Predicted peak | Peak height (test vs 200 Hz) | Nights > 1 dB (test vs 200 Hz) | Verdict |
|---|---|---|---|---|
| S0001 / 512 Hz (~5.5k nights) | 8 Hz | **+1.89 dB** vs +0.20 dB | **45%** vs 7% | Confirmed; the largest excess anywhere is 7.75-8.12 Hz |
| S0001 / 512 Hz | 16 Hz | +0.13 vs +0.05 dB | 5% vs 3% | Barely visible |
| I0002 / 500 Hz (~1.2k nights) | 5, 10 Hz | +0.20 / +0.08 dB vs +0.04 / +0.11 dB | 3% / 0% | Not meaningful; likely filtered by the recorder |
| I0006 / 1000 Hz | 10, 20 Hz | — | — | Undetermined: only 1 such night has a multitaper file, and it sits ~36 dB above the rest |

Control frequencies (3, 7, 13, 18, 24 Hz) sit at 0.02-0.21 dB in every group.
There is no sign of broadband EMG folding: the affected groups are ~1 dB lower
than their controls, not higher, so that difference is more likely hardware or
population.

**Why it matters.** A narrow (~0.4 Hz) recorder-specific line at the
theta/alpha boundary in ~45% of S0001 512 Hz nights. Small (1.9 dB ≈ 0.08 in
[-1, 1] units), but the model learns to paint it onto those nights regardless
of breathing, and it leaks into theta/alpha band-power metrics.

**Still to do.**

- Regenerate `c4_m1` and `c4_m1_multitaper` for S0001 512 Hz-source sessions
  with the upstream fix. I0002 500 Hz EEG does not need it.
- Find out why almost none of I0006's 1000 Hz sessions (hundreds listed in
  `psg_sessions_manifest.csv`) have a multitaper file, and why the one that
  does is ~36 dB off; then repeat this check on them.
- Analysis script: `scripts/data_audit/alias_check.py`.

---

## 0c. I0006 zero-filled sessions are daytime nap tests, not nights

**What they are.** About 460 I0006 sessions have EEG but no breathing file. The
ones inspected are daytime nap tests (MSLT, or the similar MWT), not overnight
PSGs:

- They start in the morning (07:00-11:28), the day after the subject's
  overnight session. Example: `sub-I0006179014829` ses-1 starts 22:15 (11.75 h,
  42 signals); ses-2 starts 11:28 the next day.
- Reduced montage: 15-16 signals, EEG only, no respiratory or SpO2 channels.
- ~20-25 min of signal every ~2 h, with the time between naps stored as exact
  zeros: 60-76% of the session.
- The BIDS sidecar still says `TaskName: PSG`, `RecordingType: continuous`,
  which hides the difference.

**The zeros are in the source EDF.** Reading raw digital samples (no MNE) from
the ses-2 EDF: 1,309 of 2,182 records are exactly 0 on both C4 and M1, and the
extracted `c4_m1` reproduces them block for block. The file is a plain
continuous EDF whose size matches its header. The extraction is not at fault.

**Why they cluster in the "latest extraction".** Earlier runs only read
`ses-1`; the session-aware re-extraction added the repeat sessions, and the
nap tests are among them. The one repeat session checked that is a real night
(`sub-I0006179013891-2`, starts 23:40, 44 signals) has breathing and is clean.

**Impact.** None on this repo's training, validation or probe: all ~460 have no
breathing file, and `list_recordings` requires breathing and EEG together.
None are in `c4_m1_multitaper_tokens_new` either. They do show up in any
analysis that lists the EEG folder alone (the earlier "~1/3 of I0006 are
near-zero" came from such a sample), and would matter for any EEG-only use,
such as training a tokenizer or computing EEG statistics.

**Fix.** For EEG-only uses, exclude sessions that start in the daytime, have
no respiratory channel, or are more than ~20% exact zeros. For this repo,
nothing needed.

**Separate, not investigated.** One I0006 1000 Hz-source night sits ~36 dB
above the site, and one 200 Hz night +26 dB (raw amplitude ~10x): a rarer
scale problem.

**Scripts.** `scripts/data_audit/i0006_level_check.py`,
`scripts/data_audit/i0006_zero_check.py` (`SITE=` for other sites),
`scripts/data_audit/edf_header.py` (EDF header without reading data),
`scripts/data_audit/edf_zero_blocks.py` (zeros per 10 min, raw samples).

---

## 0d. Some nights ~14 dB low from the `/5` hack

**Where:** `~/b2b-pretrain/utils_spec.py`, `compute_multitaper_spec`, the NSRR
spectrogram path:

```python
if eeg_file['data'].std() > 50:
    eeg /= 5  # FIXME: hack for mgh
```

**What's wrong.** It fires per file, on any recording stored in µV with a
large spread, not only mgh, and lowers that night by 20·log10(5) = 14 dB.
Per-dataset alignment (`ALIGNED_STATS`) shifts whole datasets, so it cannot
undo a shift applied to some nights only. Nights more than 10 dB below their
dataset's median (25 sampled per dataset):

| Dataset | Low nights | Gaps |
|---|---|---|
| p18c | 6/25 | -13.9 to -16.0 dB |
| stages | 3/25 | -12.4 to -18.1 dB |
| I0004 | 2/25 | ~-12 dB (HSP path has no hack; a different cause) |
| all other NSRR, other HSP | 0/25 | worst -2 to -9 dB |

The p18c cluster at ~-14 dB matches the hack exactly. **Likely, not proven:**
confirming it needs a larger sample showing a clean 14 dB gap.

**Fix.** Since the shift is exactly 14 dB, affected nights can be corrected in
place (+14 dB) without regenerating, once identified. Better: drop the hack
and regenerate. The HSP generator (`generate_spectrogram_dinaktbi.py`) does
not have it.

---

## 0e. EEG spectral shape above 28 Hz differs by pipeline

**What's wrong.** Mean spectrum relative to its 16-20 Hz level:

| Group | Drop 24 → 31 Hz | Level at 32 Hz |
|---|---|---|
| Most NSRR (mesa, mros1/2, chat1, stages, sof, cfs, ccshs, mgh) | -0.1 to -1.7 dB | -2.5 to -4.8 dB |
| shhs1/2, wsc, p18c | -2.5 to -3.7 dB | -6 to -8 dB |
| bwh (64 Hz-based script, same as HSP) | -6.0 dB | -10.1 dB |
| HSP I0002, I0003, I0004, S0001 | -5.0 to -6.9 dB | -8.6 to -11.8 dB |
| HSP I0006@200 | -2.9 dB | -6.4 dB |

Spectrograms computed from 64 Hz EEG lose an extra 4-6 dB over the top 3-4 Hz
(the last ~12% of the frequency axis). A simulation of `resample_poly` alone
explains roughly 0-3 dB of it (noisy estimate); the rest may be recorder
low-pass filters, which cannot be separated without native-rate raw EEG.

**Why it matters.** The 28-32 Hz bins partly encode which pipeline made the
file, not physiology. Not fixed by the #0 upstream fix.

**Mitigation.** Exclude or down-weight bins above ~28 Hz in the loss and
metrics, or regenerate all spectrograms through one pipeline from native-rate
EEG.

**Also noticed.** nchsdb's mean spectrum is bumpy (+3.7 dB at 16 Hz, +0.6 dB
at 28 Hz), suggesting narrow lines at multiples of 8 Hz. Not investigated.

**Scripts.** `scripts/data_audit/rolloff_check.py` (roll-off and level
outliers).

---

## 0f. Empty stage files crashed the loader (fixed)

388 of I0006's 15,050 stage files hold 0 epochs. `_load_stage` returned the
empty array, `last_sleep` became -1, the night was trimmed to 0 epochs, and
`__getitem__` raised "no overlapping breathing / EEG epochs". This crashed
`b2b_jit_all-22496925` and `-22598664` (allds-fold0 runs) within minutes. The
HSP fold `allds_w_hsp_4fold_v3/0` happens to exclude all 388, so runs on it
were not affected. Fixed: an empty stage file is now treated like a missing
one (no sleep trimming). Test: `tests/test_data.py::test_empty_stage_file_is_treated_as_missing`.

---

## 1. Breathing and EEG tokens have no shared time axis

**Where:** `b2b_jit/model.py:349-362` (`DoubleStreamBlock.forward`), plus the
absolute embeddings at `model.py:222-238` and `model.py:424-433`.

**What's wrong.** In joint attention the two streams get positions from
unrelated schemes:

- Breathing tokens: `apply_1d_rope` over the full head dimension, positions
  0..255. Token `i` covers epochs `[2i, 2i+2)`.
- EEG tokens: `apply_axial_rope`, half the head dimension rotated by frequency
  row (0..7), half by time column (0..63). Column `j` covers epochs `[8j, 8j+8)`.

Breathing token `4j` and EEG column `j` cover the same stretch of the night, but
the encoding does not say so. The two schemes also rotate different pairs of
dimensions (1-D RoPE pairs dim `m` with `m+32`; axial pairs within each half,
`m` with `m+16`), so the breathing→EEG attention score is not a function of the
time offset between the tokens at all.

The absolute sin-cos embeddings don't compensate: `sincos_1d` indexes breathing
on a 0..255 scale over the full dimension, while `sincos_2d` indexes EEG time on
a 0..63 scale in the first half of the dimension.

**Evidence.** Same content vector at every position, CPU check:

| Test | Score std |
|---|---|
| EEG→EEG, same position | ≈ 0 (relative encoding works) |
| Breathing→EEG, time-aligned pairs (`i = 4j`) | 5.46 |
| Breathing→EEG, all pairs | 5.09 |

Time-aligned pairs are no more alike than random pairs.

<details><summary>Reproduction</summary>

```python
import torch
from b2b_jit.model import apply_1d_rope, apply_axial_rope
torch.manual_seed(0)
d, gf, gt = 64, 8, 64
q, k = torch.randn(1, 1, 1, d), torch.randn(1, 1, 1, d)
qb = apply_1d_rope(q.expand(1, 1, 256, d).contiguous())[0, 0]
ke = apply_axial_rope(k.expand(1, 1, gf * gt, d).contiguous(), gf, gt)[0, 0].view(gf, gt, d)[0]
S = qb @ ke.T
print(torch.stack([S[4 * j, j] for j in range(gt)]).std(), S.std())
```
</details>

**Why it matters.** Breathing→EEG is a paired, time-locked translation; which
breathing segment drives which EEG column is the core of the task. The model can
only learn the alignment indirectly, against a position-dependent rotation that
works against it.

**Suggested fix.**

- Make `apply_axial_rope` accept explicit `(freq_pos, time_pos)` float tensors
  instead of grid sizes.
- In `DoubleStreamBlock`, rotate breathing tokens with the same axial scheme:
  a fixed frequency position (e.g. `0` or `(grid_freq - 1) / 2`), and time
  position `i * breath_patch_epochs / patch_time` (0.25 steps at the defaults),
  so token `4j` lands at EEG column `j`.
- Optionally align the absolute embeddings the same way (breathing sin-cos on
  the EEG time scale, same dimension layout as `sincos_2d`'s time half).
- The breathing-only preamble (`PlainBreathBlock`) can keep 1-D RoPE.

**Caveats.** This changes the model's function, so existing checkpoints won't
transfer cleanly and a new run is needed to measure the effect. The probe
encoder (`probe/encoder.py:135`) calls the same blocks and picks up the change
automatically. Consider gating it behind a config flag so old checkpoints still
load with the old behaviour.

---

## 2. Final sampler step doesn't reach the prediction

**Where:** `b2b_jit/sampling.py:263`.

**What's wrong.** The velocity divides by `(1 - t).clamp_min(0.05)`. On the last
step `1 - t0 = 1/steps`; once `steps > 20` that falls below the 0.05 floor and
the update no longer lands on `pred`:

| Steps | Final output |
|---|---|
| ≤ 20 | `pred` |
| 32 (default `eval_sampling_steps`, `sample_sampling_steps`) | `x_t + 0.625·(pred − x_t)` |
| 64 | `x_t + 0.312·(pred − x_t)` |

At 32 steps, `x_t` at `t = 31/32` still carries noise with std `2 · 1/32 =
0.0625`, so about 0.023 std (≈ 0.6 dB) of noise survives into every validation
sample. That inflates `val/*/l1_db` and `mse` slightly and adds speckle to
previews. Probably inherited from fresco.

**Suggested fix.** On the last step return the model prediction directly:

```python
if index == steps - 1:
    eeg = prediction
else:
    velocity = (prediction - eeg) / (1.0 - t[:, None, None, None]).clamp_min(0.05)
    eeg = eeg + velocity * (t1 - t0)
```

Keep the clamp in `diffusion.py:78` as is; it only weights the training loss.
Verify by re-scoring an existing checkpoint at 32 steps before and after.

---

## 3. Training previews ignore the artifact mask

**Where:** `b2b_jit/online_eval.py:458-473` (`run_sample_preview`), called from
`train.py:799`.

**What's wrong.** `generate()` is called without `breath_mask`, so with
`breath_artifact_mask` or `breath_flat_mask` enabled the previews condition on
tokens the model was trained to replace with the null token. `run_validation`
does pass the mask (`online_eval.py:280-294`), so only the `sample_*.png`
previews are affected.

**Suggested fix.** Pass the last training batch's `breath_mask` (sliced to
`count`) from `train.py` into `run_sample_preview` and on to both `generate()`
calls.

---

## 4. Validation metrics are slightly biased

**Where:** `b2b_jit/online_eval.py:346-360` and `b2b_jit/data.py:262-269`.

**What's wrong.**

- Metrics are averaged per batch, so a short final batch counts as much as a
  full one.
- Under DDP, `DistributedSampler(drop_last=False)` pads the validation set by
  repeating recordings so each rank has the same count, and those duplicates are
  scored.

Both shift the numbers `maybe_save_best_checkpoint` selects on.

**Suggested fix.** Accumulate sample-weighted sums (or per-sample values) and
divide by the true sample count; drop padded duplicates by index, or shard the
validation set without a padding sampler.

---

## 5. Resume repeats part of an epoch

**Where:** `b2b_jit/train.py:640-641` and `b2b_jit/data.py:285-298`.

**What's wrong.** `infinite(start_epoch=start_step // steps_per_epoch)` restarts
the current data pass from its first batch, so after a preemption the windows
already trained on in that pass are seen again. Small effect for long runs with
infrequent preemption.

**Suggested fix.** Skip `start_step % steps_per_epoch * grad_accum_steps`
batches on resume (cheap if done at the sampler-index level rather than by
loading data).

---

## Checked and found correct

- x-prediction and velocity maths, noise scale, and time sampling agree between
  `diffusion.py` and `sampling.py`.
- Classifier-free guidance null token is used for both condition dropout and
  artifact tokens.
- `unpatchify` ordering matches the patch embedding.
- Breathing/EEG pairing: cropping, padding, and last-sleep trimming line up on
  the 30 s grid.
- Padding and dropped-window masks in the loss.
- Visit-expanded fold exclusions match the fold-file format.
- dB↔linear conversion in the b2b-comparable metrics (`10**(2.5x+0.5)`).
- Per-rank seed offsets, EMA and frozen-parameter setup order.
- Probe encoder forward pass matches the model forward.
