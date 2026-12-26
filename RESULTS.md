# RESULTS — breathing → EEG (+ cardiac) translation: what we tried and what we found

Period covered: 2026-09-27 to 2026-10-04. Every number below points to the
script / config / log / CSV that produced it (§10). Numbers quoted from W&B or
validation are EMA weights unless stated.

**Setup common to every run.** x-prediction flow-matching denoiser
(`b2b_jit/`), breathing (abdominal belt, 10 Hz) → C4-M1 multitaper EEG
spectrogram (256 × 512 epochs = 4.27 h crops), capacity-matched to
b2b-pretrain-charlie (8 breathing-only blocks + 8 joint blocks, hidden 768,
SwiGLU 2.0), batch 512, LPIPS 0.05 + band-correlation 0.02 on EEG.
Split: charlie's `trainsub_oodeval/0` — train on 16 cohorts (122,649 windows;
mros1/2, mesa, p18c, chat1–3, stages, nchsdb, ccshs, I0002–I0006, S0001,
sleepfm), validate on 7 held-out cohorts (17,747 windows; shhs1, shhs2, mgh,
wsc, sof, cfs, bwh). The held-out cohorts are clean for every encoder here,
including charlie's ts300 (same split).

---

## 0. Headline conclusions

1. **The breathing encoder carries broad, demography-independent disease
   information** — far more than SleepFM's respiratory branch: on 92 prevalent
   labels over 16,230 held-out recordings, matched AUROC 0.594–0.601 vs 0.547
   for SleepFM (1 belt) and 0.482 for demographics (§8.1).
2. **ECG-waveform scalograms are the wrong cardiac target**: breathing cannot
   predict heart-rate level or waveform shape; the model learnt only event
   timing and stayed worse than a constant baseline (§3).
3. **An HRV spectrogram target is learnable** (VLF/LF/HF over-time correlation
   0.77/0.62/0.46) **and adds a small, significant gain** on prevalent disease:
   +0.008 overall (p = 0.005), +0.007 cardiac (p = 0.035), +0.016 endocrine
   (p = 0.003) over EEG-only (§8.1).
4. **But most within-night HRV information is already in an EEG-only encoder**
   (linear readout 0.74/0.57/0.42 vs 0.76/0.59/0.43 for the best HRV-trained
   one), and **no encoder knows night-level heart rate or HRV** (R² ≈ 0.12) —
   the target removes it by design (§7.1).
5. **A separate HRV decoder (dual-decoder) removes the EEG cost** of the
   cardiac target (EEG back to EEG-only level) and puts slightly more HRV into
   the encoder, but changes no downstream number detectably (§5, §8).
6. **Incident-outcome benchmarks on SHHS1 are underpowered** to rank encoders
   (paired CIs ±0.04–0.05 on means, ±0.10–0.15 per outcome); all encoders tie.
   **All-cause mortality is the strongest endpoint** (matched C 0.62–0.64 vs
   0.50 for demographics), but neither a proper Cox head, richer night
   summaries, nor an "age gap" moves it; a full-PSG feature summary scores
   lower (0.59) (§8.5).
7. **LPIPS does not control EEG texture** here: band-balanced LPIPS and 4–10×
   stronger LPIPS leave 32-step sample texture unchanged (§6).

---

## 1. Data fixes (detail in `BUGS_TO_FIX.md`)

| Issue | Effect | Fix |
|---|---|---|
| HSP breathing time base (`fs_original // 4` in `_master_resample`) | I0002/I0006/S0001 breathing stretched 25/24 (or ~1.008): up to ~20 min late by morning on ~45k training nights | loader `breath_timebase_fix` (resample onto the EEG time base); re-extraction with exact `resample_poly` into `/orcd/compute/dinaktbi/001/2026/extracted_v2` (originals untouched) |
| 3-tap FIR aliasing in the old extractor | aliased energy (8 Hz peak on S0001 512 Hz sources) | v2 extraction uses `resample_poly` |
| 388 empty I0006 stage files | loader crash (`last_sleep = -1`) | empty stage file = missing |
| Breathing cache | — | `scripts/cache_breathing.py`, records `timebase_scale`; training 1.86 → 3.52 steps/s |

---

## 2. Runs

| Run (job) | Config | Cardiac target | Key change | Best EEG `l1_all` (step) |
|---|---|---|---|---|
| EEG-only (24333863) | `pretrain_trainsub_oodeval_eegonly_b2bmatch_bs512.yaml` | — | control | **0.1161** (18.75k) |
| Scalogram v1, exclusive | `..._ecg_b2bmatch_bs512_excl.yaml` | ECG scalogram | exclusive-modality training | 0.1211 (25k) |
| Scalogram v2 (24240710) | `..._ecg_b2bmatch_bs512_excl_ecgv2.yaml` | ECG scalogram | + per-night gain removal, ECG band-corr loss 0.05 | 0.1212 (12.5k) |
| HRV, single decoder (24291185) | `..._hrv_b2bmatch_bs512_excl.yaml` | HRV spectrogram | HRV replaces scalogram | 0.1221 (37.5k) |
| **HRV, dual decoder** (24456825) | `..._hrv_dualdec_nobneck_bs512.yaml` | HRV | shared timestep-free encoder + separate 4-block HRV decoder, no breathing bottleneck, no exclusive training | 0.1178 (18.75k) |
| Dual + band LPIPS (24490538, stopped 15k) | `..._dualdec_nobneck_bandlpips_bs512.yaml` | HRV | band-balanced EEG LPIPS | ≈ dual |
| Dual, LPIPS 0.2 / 0.5 (24500714/5) | `..._dualdec_nobneck_lpips{0p2,0p5}_stop18750.yaml` | HRV | EEG LPIPS weight 0.2 / 0.5, stopped at 18,750 on the same schedule | 0.1185 / 0.1181 |

"Exclusive-modality training": each window trains ONE target channel (EEG or
ECG); the other channel is pure noise, so neither modality can be read off the
other (otherwise the decoder can shortcut ECG↔EEG and the breathing encoder
learns less). It halves the supervision each target gets.

---

## 3. ECG scalogram as the cardiac target — does not work

**Target.** ECG scalogram (0.5–40 Hz, log rows), clipped [−40, 20] dB → [−1, 1].

**v1 (exclusive), diagnostic at 25k** (`scripts/data_audit/ecg_diagnostic.py`,
199 windows with ≥ 64 ECG epochs; over-time correlation of hr / harm / qrs band power):

| breathing input | hr | harm | qrs | ECG L1 |
|---|---|---|---|---|
| real | 0.239 | 0.271 | 0.460 | 0.156 |
| shuffled (another night) | 0.039 | 0.114 | 0.135 | 0.163 |
| null token | −0.056 | −0.102 | −0.034 | 0.164 |
| constant (cohort-mean ECG) | — | — | — | **0.139** |

The model tracks *when* things happen (real − shuffled +0.20 on hr, real >
shuffled on 74% of windows) but its ECG is **worse than outputting each
cohort's mean ECG**.

**v2 (gain normalisation + ECG band-correlation loss)**: validation at 12.5k
0.30 / 0.37 / 0.51; diagnostic 0.267 / 0.384 / 0.513 real vs 0.059 / 0.214 /
0.203 shuffled — the breathing-specific margin (+0.21 / +0.17 / +0.31) is the
same as v1's; the loss raised breathing-independent structure only. Later
validations declined (87.5k: 0.252 / 0.282 / 0.448).

**Why.** Previews: the generated heart-rate line sits at ~1.0–1.1 Hz for
everyone (true 0.9–1.7 Hz), no harmonics — a population-average heart. Whole-
night variance decomposition of the scalogram over 20 cohorts: cohort scalar
1.4%, cohort shape 10.3%, recording scalar 14.6%, recording shape 24.4%,
within-night 49.4% — about half is per-person level/morphology that breathing
cannot carry. (wsc's odd 141-bpm "HR peak" is a weak fundamental, not a wrong
frequency axis: best-matching scale 1.0 on 12/12 nights,
`scripts/data_audit/scalogram_freq_axis_check.py`.)

---

## 4. HRV spectrogram as the cardiac target

**Feasibility** (`scripts/data_audit/hrv_feasibility.py`; 250 held-out nights;
the same ridge predictor from hand-made breathing features for every target;
over-time Pearson per 512-epoch window):

| target | real | shuffled |
|---|---|---|
| EEG delta / sigma (reference) | 0.39 / 0.42 | 0.01 / 0.05 |
| scalogram hr / harm / qrs | 0.21 / 0.20 / 0.29 | 0.03 / 0.09 / 0.09 |
| HRV: mean HR / log LF / log HF / log RMSSD | **0.39 / 0.50** / 0.21 / 0.13 | ≈ 0 |

**Extraction** (`b2b_jit/hrv.py`, `scripts/extract_hrv_spectrograms.py`;
`datasets/<cohort>/hrv_spectrograms/<uid>.npz`, 132,961 nights = 21,506 NSRR
+ 111,455 HSP, 30 errors = recordings < 1 epoch). R-peaks: 5–25 Hz band-pass,
polarity by tail, adaptive threshold, parabolic refinement; R-R kept within
0.33–2.0 s and 20% of the local median; HR interpolated to 4 Hz; per 30-s
epoch a centred 5-min window, linear detrend, multitaper PSD (NW 2.5, 4
tapers), 256 log rows 0.01–0.5 Hz, dB. Loader: night-median removed, ±25 dB →
[−1, 1], unusable epochs masked, sustained broadband-hot runs (≥ 20 epochs,
> +10 dB; noisy ECG) masked (0.1–1.4% of in-sleep epochs, 4.6% in I0004).
Standard-practice caveats: 64 Hz NSRR ECG (guidelines want 250–500 Hz), VLF
from 5-min windows is coarse, rows > 0.4 Hz are partly interpolation, mean HR
and night level removed by design. Not yet validated against NSRR's own HRV
summaries.

The **RSA line** (bright horizontal line at the breathing rate, 0.2–0.3 Hz,
rows ~195–220) is the breathing rate; its brightness is vagal tone.

---

## 5. Generation results (validation, held-out cohorts)

| | EEG-only | Scalogram v2 | HRV single | **HRV dual** |
|---|---|---|---|---|
| best `l1_all` | **0.1161** | 0.1212 | 0.1221 | 0.1178 |
| δ / σ / β correlation | 0.689 / 0.558 / 0.757 | ~0.64 / 0.51 / 0.72 | 0.684 / 0.561 / 0.752 | **0.693 / 0.563 / 0.762** |
| relative δ power corr | 0.678 | ~0.62 | 0.662 | 0.677 |
| SWA level / slope (within cohort) | 0.227 / 0.714 | — | — | **0.238 / 0.725** |
| HRV VLF / LF / HF | — | — | 0.768 / 0.619 / 0.462 | **0.780 / 0.630 / 0.474** |

- At matched steps, exclusive-modality runs lose 2–5% EEG `l1_all` (EEG is
  the target in only ~55–58% of windows); the scalogram also costs δ −0.04,
  σ −0.07, β −0.05. The dual decoder (both targets every window) recovers EEG.
- Every run peaks early (EEG ~19k steps ≈ 78 epochs; HRV ~25k) then drifts.
- **SWA metrics** (added to validation, `online_eval.swa_window_stats`): per
  window, NREM 0.5–4 Hz dB level and decay slope; across-recording Pearson,
  pooled and within cohort. The model gets each person's SWA *dynamics* right
  (slope 0.71–0.73) but only weakly their *level* (0.23–0.24).

---

## 6. LPIPS on EEG spectrograms

- **Sensitivity per band** (`scripts/data_audit/lpips_band_sensitivity.py`):
  LPIPS change per unit pixel change when one band loses texture. Whole-image
  LPIPS: beta is half the image (linear 0–32 Hz axis) so it dominates the
  total, yet per pixel it is ~2.4× *less* sensitive than alpha/sigma; spread
  max/min 3.54. Contrast is not the cause: beta has the *highest* temporal
  std (0.168), nothing is clamped. **Band-balanced LPIPS** (each band cropped
  to 64 rows at full time resolution, combined with weights
  [1.221, 0.836, 0.847, 0.916, 1.179]) → max/min 1.00
  (`SpectrogramLPIPS(mode="bands")`).
- **Training effect: none.** Band LPIPS: identical validation and samples,
  +54% step time. LPIPS is ~11–13% of the loss at 0.05.
- **Texture** (`scripts/data_audit/texture_check.py`; generated ÷ true
  epoch-to-epoch roughness, 32-step samples, step 18,750):

| EEG LPIPS | δ | θ | α | σ | β |
|---|---|---|---|---|---|
| 0.05 | 0.67 | 0.62 | 0.64 | 0.68 | 0.80 |
| 0.2 | 0.68 | 0.64 | 0.65 | 0.69 | 0.81 |
| 0.5 | 0.67 | 0.63 | 0.64 | 0.68 | 0.77 |
| (1-step posterior mean, 0.05) | 0.36 | 0.29 | 0.34 | 0.38 | 0.51 |

  Samples carry ~60–80% of true texture whatever the LPIPS weight; beta is the
  *best*-textured band. The deficit is from the sampler / x-prediction, not the
  loss. Validation metrics barely change (σ/β +0.005–0.01 at 0.2–0.5).

---

## 7. What is in the breathing encoder (`preamble` = 8 breathing-only blocks)

### 7.1 Cardiac content (`scripts/data_audit/encoder_hrv_probe.py`, 5,747 SHHS1 nights)

Within night (token → true per-minute HRV band / HR, per-night Pearson):

| encoder | VLF | LF | HF | HR |
|---|---|---|---|---|
| EEG-only | 0.739 | 0.567 | 0.416 | 0.662 |
| EEG + scalogram | 0.739 | 0.565 | 0.421 | 0.679 |
| EEG + HRV single | 0.750 | 0.581 | 0.427 | 0.673 |
| **EEG + HRV dual** | **0.759** | **0.586** | **0.433** | 0.672 |

Night level (night-mean embedding → true night value, CV R²): mean HR
0.12–0.14, HR SD ≤ 0.03, VLF/LF/HF power ≤ 0.15 / 0.09 / ~0 for every
encoder. Linear CKA EEG-only vs others: 0.88–0.92 (night means), 0.69–0.79
(tokens).

### 7.2 Age (`sleepfm-vs-b2b/age_gap.py`; ridge on night-mean embeddings
trained on bwh/cfs/mgh/sof/wsc adults, tested on SHHS1)

| encoder | R² | r | MAE |
|---|---|---|---|
| EEG-only | 0.415 | 0.683 | 6.7 y |
| HRV single | 0.433 | 0.705 | 6.6 y |
| HRV dual | **0.452** | 0.707 | **6.5 y** |
| ts300 | 0.281 | 0.704 | 7.5 y |

(ts300's lower R² is cross-cohort calibration; its correlation is the same.)

---

## 8. Downstream disease prediction (`/home/chaoli/sleepfm-vs-b2b`)

Encoders are probed frozen. JIT tokens are the raw residual stream (std ~20),
so **every arm, ts300 included, is standardised per feature on training data**;
compare only within these tables. "Matched" = case/control pairs only within
strata (stated per table) — removes demographics; a demographics-only model
must fall to ~0.5, and does in every table.

### 8.1 Prevalent disease — 92 labels, study 9 (main result)

16,230 recordings / 7 held-out cohorts, 4-fold subject-level CV (every
recording tested once), SleepFM's probe head, embedding only. Matched AUROC
(sex × 5-y age × cohort), paired bootstrap vs EEG-only
(`slurm/cv9_jit.sbatch`, `pool_folds_jit.py`, `logs/cv9_delta_24671836.out`).

| category | SleepFM 1 belt | **EEG-only** | **HRV single** | HRV dual | ts300 |
|---|---|---|---|---|---|
| **ALL (92)** | 0.547 | 0.594 | **0.601** (+0.008 [+0.003,+0.012], p 0.005) | 0.599 (+0.006, p 0.015) | 0.600 (+0.007, p 0.025) |
| cardiac | 0.559 | 0.600 | **0.607** (+0.007 [+0.000,+0.012], p 0.035) | 0.605 (p 0.15) | 0.609 (p 0.05) |
| CNS | 0.530 | 0.662 | 0.674 (p 0.065) | **0.676** (p 0.035) | 0.679 (p 0.015) |
| endocrine | 0.562 | 0.604 | **0.620** (+0.016, p 0.003) | 0.612 (p 0.075) | 0.617 (p 0.08) |
| sleep | 0.535 | 0.573 | 0.581 | 0.570 | 0.572 |
| respiratory | 0.550 | 0.572 | 0.576 | 0.578 | 0.568 |
| GI / other | 0.510 / 0.529 | 0.520 / 0.539 | ns | ns | ns |

EEG-only vs SleepFM (1 belt): **+0.047 [+0.039, +0.055]** overall, +0.132 CNS,
+0.041 cardiac, +0.041 endocrine (all p ≤ 0.003).

### 8.2 SHHS1 incident CVD (SleepFM's split: 3,791 train/val, 2,000 test)

Breathing encoder, matched C (sex × 1-y age × BMI/2), 7 outcomes (Fig. 3's six
+ angina_ever), paired 95% CI vs EEG-only (`paired_cox_ci.py`):

| recipe | EEG-only | scalogram v2 | HRV single | HRV dual | ts300 |
|---|---|---|---|---|---|
| embedding only | 0.598 | 0.596 (−0.002 ±0.045) | 0.599 (+0.001 ±0.04) | 0.589 (−0.009 [−0.049,+0.030]) | 0.602 |
| + demographics (SleepFM's demo branch) | 0.589 | 0.613 (+0.024 [−0.022,+0.074]) | 0.598 | 0.590 | 0.604 |
| incremental over frozen demographics (unmatched; demo 0.809) | 0.813 | 0.814 | 0.814 | 0.814 | 0.815 |

Per-outcome CIs are ±0.10–0.15; nothing differs. A post-hoc "HRV helps
non-fatal events" pattern (non-fatal − fatal +0.096, one-sided p 0.03) **did
not replicate** on the dual decoder (non-fatal −0.002). The C-index probe
mean-pools the night (so it reads only night-level features, which are the
same across encoders, §7.1) and its test set is small.

Ground-truth images as features (true HRV / scalogram through the same head)
score *below* the embeddings (matched 0.52–0.58) — the mean-pool + LayerNorm
head cannot read spectrogram dynamics, so that "upper bound" is invalid.

### 8.3 Other SHHS1 endpoints (`--outcome_set extra`, SleepFM split)

All-cause mortality (446 test deaths): matched C demographics 0.541, EEG-only
0.643, HRV single 0.637, **dual 0.654**, ts300 0.648; with demographics,
unmatched 0.798–0.818 vs 0.792 demographics. Revascularisation / PTCA / CABG /
probable MI: matched 0.52–0.56, no encoder differs.

### 8.4 Incident atrial fibrillation (`afib_probe.py`; 332 cases / 2,887, binary, cross-fitted)

| arm | AUROC | matched AUROC (sex × 1-y age × BMI/2) |
|---|---|---|
| demographics | **0.831** | 0.497 |
| EEG-only / HRV single / HRV dual / scalogram / ts300 | 0.76–0.78 | 0.531 / 0.540 / 0.545 / 0.548 / 0.536 |
| true night-level HRV | 0.656 | 0.561 |
| true HRV + demographics | 0.830 | 0.536 |

AF in SHHS1 is age-driven; even true HRV adds nothing over demographics.

### 8.5 All-cause mortality benchmark (`mortality_bench.py`, `age_gap.py`)

All 5,791 SHHS1 nights, 1,302 deaths, cross-fitted 5-fold × 3, full-batch
ridge Cox (Breslow, L2 by inner CV; checked against lifelines), matched pairs
8,294 (sex × 1-y age × BMI/2). Calibration: trained/tested on SleepFM's split
it gives EEG-only 0.642 (probe_cox: 0.643).

| arm | Harrell C | matched C [95% CI] |
|---|---|---|
| demographics | 0.785 | 0.502 |
| PSG reference (AHI, SpO₂, architecture, arousal index, true EEG band power by stage, true HRV) | 0.739 | 0.591 [0.563, 0.619] |
| PSG reference + demographics | 0.802 | 0.616 |
| EEG-only, night mean | 0.765 | 0.623 [0.596, 0.651] |
| EEG-only, best pooling (distribution) | 0.769 | 0.629 (+0.006, ns) |
| HRV single, per-stage pooling | 0.774 | 0.632 (+0.009, ns) |
| HRV dual, best pooling | 0.772 | 0.625 |
| **ts300**, per-stage pooling | 0.787 | **0.643** (+0.020 [−0.001, +0.042]) |
| ts300 everything + demographics | **0.805** | 0.639 |
| age gap alone (no SHHS1 fitting) | 0.55–0.56 | 0.565–0.585 |
| embedding + age gap | — | no change (−0.001 to −0.012) |

- The SleepFM test split was favourable: whole-cohort EEG-only is 0.623, not 0.642.
- Head (full-batch Cox, single task, tuned ridge, PCA 32/64/128) and pooling
  (mean+std, quantiles, per-stage + time-in-stage, halves, all) add ≤ 0.009.
- The learned embedding beats a full clinical PSG summary (0.62–0.64 vs 0.59).
- The age gap explains ~half the matched signal but is redundant with the embedding.
- The remaining lever is the encoder (ts300 +0.02, trained ~4× longer than our
  EEG-L1-selected checkpoints); not yet tested.

### 8.6 SleepFM full montage (from `sleepfm-vs-b2b/EXPERIMENTS.md` §43; external, unpaired)

SHHS1 Fig. 3 outcomes, matched mean: demographics 0.526, SleepFM 1 belt 0.529,
**SleepFM full montage 0.596**, ts300 1 belt 0.634, our encoders ~0.60–0.61.
Unmatched: full montage 0.789 vs demographics 0.803.

---

## 9. Open questions / next steps

- Checkpoint choice: downstream vs training length (our probed checkpoints are
  EEG-L1-best at ~78 epochs; ts300 is 300 epochs).
- An HRV target that keeps night-level information (global normalisation +
  heart-rate rows), after checking that night-level HRV is prognostic.
- The corrected incident-outcome analysis: cross-fitted risk scores on all
  5,791 nights, Cox adjusted for Framingham factors + AHI, hazard ratio per SD
  and nested likelihood-ratio tests (encoder B adds to encoder A?).
- Validate the HRV extraction against NSRR's SHHS HRV summaries.
- Seed variance of training runs (never measured).

---

## 10. File index

**Code (`b2b-pretrain-jit`)**: `b2b_jit/hrv.py` (R-peaks, HRV spectrogram);
`b2b_jit/model.py` (`DualDecoderDenoiser`, `ImageDecoder`, `DirectBreathEmbed`);
`b2b_jit/perceptual.py` (`SpectrogramLPIPS` band mode, ECG/HRV band losses);
`b2b_jit/datasets/signal.py` (HRV normalisation, artefact mask, ECG gain);
`b2b_jit/online_eval.py` (SWA metrics, HRV/ECG metrics); config fields
`ecg_kind`, `model_arch`, `hrv_decoder_depth`, `breath_bottleneck`,
`lpips_mode`, `lpips_band_*`, `stop_after_step`. Tests: `tests/` (266 pass).

**Analysis scripts (`scripts/data_audit/`)**: `ecg_diagnostic.py`,
`hrv_feasibility.py`, `scalogram_freq_axis_check.py`, `hrv_artifact_check.py`,
`encoder_hrv_probe.py`, `swa_check.py`, `lpips_band_sensitivity.py`,
`texture_check.py`.

**Downstream (`/home/chaoli/sleepfm-vs-b2b`)**: `extract_jit_embeddings.py`,
`extract_gt_ecg_embeddings.py`, `paired_cox_ci.py`, `afib_probe.py`,
`mortality_bench.py`, `age_gap.py`, `pool_folds_jit.py`; `slurm/jit_extract.sbatch`,
`jit_cox.sbatch`, `jit_cox_extra.sbatch`, `cv9_jit.sbatch`, `gt_ecg_*.sbatch`;
results in `analysis9/` (`paired_ci_*`, `cox_matched_*`, `afib_probe.csv`,
`mortality_bench.csv`, `age_gap_mortality*.csv`); embeddings in
`/orcd/pool/007/chaoli/jit_{eegbest,hrvbest,dualbest,ecgv2}_preamble_emb`;
frozen checkpoints in `/orcd/pool/007/chaoli/frozen_ckpt/`.

**Logs**: training `scripts/output/b2b_jit_all-<job>.txt`; analyses
`scripts/output/*-<job>.txt`, `sleepfm-vs-b2b/logs/`.
