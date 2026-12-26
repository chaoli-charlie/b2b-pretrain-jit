"""Downstream disease probing for b2b-jit checkpoints.

Two stages.  Extraction runs the frozen denoiser over every labelled subject in
a fold once and caches a small per-subject token matrix.  Probing then trains
one MIL head per disease on that cache, which makes a 30-plus-label sweep a
matter of minutes instead of a matter of GPU-days.

The protocol follows b2b-pretrain-charlie's v7 recipe (attention MIL pooling,
BN-whitened 2-layer MLP head with dropout 0.4, LARS at blr 0.1, weight decay
1e-4, 75 epochs with 10 warmup, EMA 0.995 used for the final evaluation) so
that per-disease AUROC is comparable to the b2b numbers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

from ..config import TrainConfig
from ..datasets.paths import resolve_data_root
from .dataset import build_probe_entries, label_universe, load_label_map
from .dataset import eeg_path_for
from .demographics import FIELDS, build_matrix, load_demographics
from .encoder import TAPS, load_encoder
from .extract import (
    cache_key,
    extract_eeg_features,
    extract_representations,
    load_cache,
    save_cache,
)
from .heads import EMAModel, ProbeHead, pad_bags
from .optim import LARS, adjust_learning_rate

def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUROC via the Mann-Whitney U identity, with ties handled by mid-ranks.

    Implemented here rather than imported from scikit-learn, which is not in
    this environment -- and installing it would mean touching a conda env that
    training jobs are actively running from.
    """
    y_true = np.asarray(y_true).astype(bool)
    n_pos = int(y_true.sum())
    n_neg = int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(np.asarray(y_score, dtype=np.float64))
    return float(
        (ranks[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


# The expanded file: same label definitions (verified -- 8,418 shared subjects
# agree 100% on benzo) but 29,415 subjects instead of 22,647 and 151 columns
# instead of 32. On allds_w_hsp_4fold/0 it gives 56 labels with >=100
# validation positives, against 13. It is also what the collaborator uses:
# their benzo test-set count of 466 reproduces only with this file.
DEFAULT_LABEL_CSV = (
    "/orcd/data/dinaktbi/001/b2b/vars_of_interest_8/disease_labels_expanded.csv"
)
DEFAULT_SPLIT_ROOT = "/orcd/data/dinaktbi/001/b2b/vars_of_interest_8"

# The 32 columns swept by scripts/linprobe/v7_recipe_all_diseases.
ALL_DISEASES = (
    "alzh", "hypertension", "chf", "benzo",
    "digitalis_preparations", "nitrates", "phosphodiesterase_inhibitors",
    "immediate_release_ccbs", "thiazolidinediones", "estrogens", "alpha_blockers",
    "loop_diuretics", "liver_disease", "slow_release_diltiazem", "vasodilators",
    "xanthine", "emphysema", "erectile_dysfunction_drug", "progestins", "depression",
    "kidney_failure", "biguanides", "restless_leg", "oral_hypoglycemic",
    "sympathomimetics", "diabetes", "stroke", "copd", "prknsn",
    "oral_anticoagulants", "anticholinergics", "insulin",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="b2b-jit checkpoint_*.pt")
    parser.add_argument("--weights", default="ema", choices=["ema", "model"])
    parser.add_argument(
        "--tap", default="joint_breath", choices=[*TAPS, "eeg_true"],
        help="'eeg_true' uses the GROUND-TRUTH EEG spectrogram as the feature, "
             "touching no model -- the ceiling the breathing taps are measured "
             "against. It still requires --checkpoint, only to read that run's "
             "config so the fold and geometry match exactly.",
    )
    parser.add_argument("--tap-t", type=float, default=0.0,
                        help="diffusion time fed to the encoder; 0 == pure noise, "
                             "which is what the sampler starts from at inference")
    parser.add_argument("--diseases", default="all",
                        help="'all' or a comma-separated list of label columns")
    parser.add_argument("--label-csv", default=DEFAULT_LABEL_CSV)
    parser.add_argument("--split-root", default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--var-split", default="allds/0",
                        help="fold used for the probe; must be the fold the "
                             "checkpoint was pretrained with, or the probe's "
                             "validation subjects leak into pretraining")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--bwh-root", default=None)
    parser.add_argument("--channel", default="abdominal")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default=None,
                        help="where extracted representations live (default: "
                             "<output-dir>/../probe_cache)")
    parser.add_argument("--token-groups", type=int, default=16,
                        help="tokens kept per crop after mean-pooling groups of "
                             "consecutive tokens; 1 is per-crop mean pooling")
    parser.add_argument("--max-crops", type=int, default=0, help="0 = whole night")
    parser.add_argument("--extract-batch-subjects", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128,
                        help="subjects per step; b2b used 32 with accum 4")
    parser.add_argument("--blr", type=float, default=0.1,
                        help="lr per 256 effective batch, scaled linearly")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--linear-head", action="store_true",
                        help="linear classifier instead of the 2-layer MLP")
    parser.add_argument(
        "--demographics", default="none",
        choices=["none", "age_sex", "age_sex_bmi", "only"],
        help="concatenate per-subject covariates to the pooled representation. "
             "'only' drops the representation entirely and fits the head on "
             "demographics alone -- the control that says how much of any "
             "fused result is just age and sex.",
    )
    parser.add_argument(
        "--demo-csv-root",
        default="/orcd/data/dinaktbi/001/b2b/datasets/csv",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sampling-steps", type=int, default=0,
                        help="only used by --tap spec; 0 = use the checkpoint's "
                             "own eval_sampling_steps (1 for these runs, where "
                             "the 1-step Euler solve is exactly the "
                             "x-prediction, i.e. the conditional mean)")
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--force-extract", action="store_true")
    return parser


# --------------------------------------------------------------------------
# Stage 1 — representations
# --------------------------------------------------------------------------

def ensure_cache(args, device: torch.device) -> tuple[Path, dict]:
    data_root = resolve_data_root(args.data_root)
    key = cache_key(
        args.checkpoint,
        args.weights,
        args.tap,
        args.tap_t,
        args.token_groups,
        {
            "var_split": args.var_split,
            "channel": args.channel,
            "max_crops": args.max_crops,
            "label_csv": args.label_csv,
            # Artefact settings are not in the key: they come from the
            # checkpoint's own config, so the checkpoint path already pins them.
            "sampling_steps": args.sampling_steps if args.tap == "spec" else 0,
            "guidance_scale": args.guidance_scale if args.tap == "spec" else 0.0,
        },
    )
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(args.output_dir).parent / "probe_cache"
    cache_path = cache_dir / f"reps_{args.tap}_{args.weights}_{key}.npz"

    if cache_path.is_file() and not args.force_extract:
        print(f"[cache] reusing {cache_path}")
        _, _, meta = load_cache(cache_path)
        return cache_path, meta

    if args.tap == "eeg_true":
        return _ensure_eeg_cache(args, cache_path)

    encoder, cfg, step, unexpected = load_encoder(
        args.checkpoint,
        weights=args.weights,
        device=device,
        tap=args.tap,
        tap_t=args.tap_t,
        sampling_steps=args.sampling_steps,
        spec_token_groups=args.token_groups,
        guidance_scale=args.guidance_scale,
    )
    print(
        f"[encoder] tap={args.tap} weights={args.weights} step={step} "
        f"dim={encoder.embed_dim} tokens/crop={encoder.tokens_per_crop} "
        f"crop_len={cfg.crop_len}"
    )
    if unexpected:
        print(f"[encoder] ignored checkpoint keys: {unexpected}")

    uids = label_universe(args.label_csv)
    entries, stats = build_probe_entries(
        uids,
        args.split_root,
        args.var_split,
        data_root,
        channel=args.channel,
        bwh_root=args.bwh_root,
    )
    print(f"[data] {args.var_split}: {stats}")
    if not entries:
        raise SystemExit("no labelled recordings resolved; check --var-split and --data-root")

    samples = [(path, 0) for path, _, _, _ in entries]
    started = time.time()
    reps, _ = extract_representations(
        encoder,
        samples,
        crop_len=cfg.crop_len,
        device=device,
        token_groups=args.token_groups,
        batch_subjects=args.extract_batch_subjects,
        max_crops=args.max_crops,
        num_workers=args.num_workers,
        breath_patch_epochs=cfg.breath_patch_epochs,
        # Condition exactly as the checkpoint was trained to be conditioned.
        artifact_mask=cfg.breath_artifact_mask,
        artifact_token_threshold=cfg.artifact_token_threshold,
        flat_mask=cfg.breath_flat_mask,
        flat_rel_threshold=cfg.flat_rel_threshold,
        flat_abs_threshold=cfg.flat_abs_threshold,
    )
    meta = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "step": step,
        "weights": args.weights,
        "tap": args.tap,
        "tap_t": args.tap_t,
        "token_groups": args.token_groups,
        "embed_dim": encoder.embed_dim,
        "artifact_mask": cfg.breath_artifact_mask,
        "flat_mask": cfg.breath_flat_mask,
        "var_split": args.var_split,
        "channel": args.channel,
        "uids": [uid for _, _, uid, _ in entries],
        "datasets": [dataset for _, dataset, _, _ in entries],
        "is_val": [bool(is_val) for _, _, _, is_val in entries],
        "stats": stats,
        "extract_seconds": round(time.time() - started, 1),
    }
    save_cache(cache_path, reps, np.zeros(len(reps), dtype=np.int64), meta)
    print(f"[cache] wrote {cache_path} in {meta['extract_seconds']}s")
    del encoder
    torch.cuda.empty_cache()
    return cache_path, meta


# --------------------------------------------------------------------------
# Stage 2 — per-disease heads
# --------------------------------------------------------------------------

def _ensure_eeg_cache(args, cache_path):
    """Build the ground-truth-EEG cache: same subjects and fold, no model."""
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = TrainConfig()
    cfg.update_from_mapping(checkpoint["config"])
    cfg.resolve()
    del checkpoint

    data_root = resolve_data_root(args.data_root)
    uids = label_universe(args.label_csv)
    entries, stats = build_probe_entries(
        uids, args.split_root, cfg.var_split, data_root,
        channel=args.channel, bwh_root=args.bwh_root,
    )
    print(f"[data] {cfg.var_split}: {stats}")

    keep = []
    for path, dataset, uid, is_val in entries:
        eeg = eeg_path_for(dataset, uid, data_root, cfg.eeg_channel)
        if eeg.is_file():
            keep.append((path, dataset, uid, is_val, eeg))
    print(
        f"[data] ground-truth EEG available for {len(keep)}/{len(entries)} "
        f"labelled subjects"
    )
    if not keep:
        raise SystemExit("no EEG spectrograms resolved")

    started = time.time()
    reps, _ = extract_eeg_features(
        [(p, 0) for p, _, _, _, _ in keep],
        [e for _, _, _, _, e in keep],
        [d for _, d, _, _, _ in keep],
        crop_len=cfg.crop_len,
        token_groups=args.token_groups,
        freq_bins=cfg.freq_bins,
        max_crops=args.max_crops,
        num_workers=args.num_workers,
    )
    meta = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "step": 0,
        "weights": "eeg_true",
        "tap": "eeg_true",
        "tap_t": 0.0,
        "token_groups": args.token_groups,
        "embed_dim": 2 * cfg.freq_bins,
        "var_split": cfg.var_split,
        "channel": cfg.eeg_channel,
        "uids": [uid for _, _, uid, _, _ in keep],
        "datasets": [d for _, d, _, _, _ in keep],
        "is_val": [bool(v) for _, _, _, v, _ in keep],
        "stats": stats,
        "extract_seconds": round(time.time() - started, 1),
    }
    save_cache(cache_path, reps, np.zeros(len(reps), dtype=np.int64), meta)
    print(f"[cache] wrote {cache_path} in {meta['extract_seconds']}s")
    return cache_path, meta


def probe_one_disease(
    disease: str,
    reps: list[np.ndarray],
    meta: dict,
    args,
    device: torch.device,
    demo_matrix: np.ndarray | None = None,
    demo_fields: tuple[str, ...] = (),
) -> dict:
    label_map = load_label_map(args.label_csv, disease)
    uids = meta["uids"]
    is_val = meta["is_val"]

    train_idx, val_idx = [], []
    for index, uid in enumerate(uids):
        if uid not in label_map:
            continue
        (val_idx if is_val[index] else train_idx).append(index)

    def labels_of(indices):
        return np.asarray([label_map[uids[i]] for i in indices], dtype=np.int64)

    y_train, y_val = labels_of(train_idx), labels_of(val_idx)
    if len(val_idx) == 0 or len(np.unique(y_val)) < 2 or len(np.unique(y_train)) < 2:
        return {
            "disease": disease,
            "auroc": float("nan"),
            "auroc_ema": float("nan"),
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "pos_train": int(y_train.sum()) if len(y_train) else 0,
            "pos_val": int(y_val.sum()) if len(y_val) else 0,
            "skipped": "one class or empty validation set",
        }

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    demo_only = args.demographics == "only"
    demo_dim = 0 if demo_matrix is None else demo_matrix.shape[1]
    # In 'only' mode the representation is replaced by a single constant token,
    # so the MIL pool has nothing to discriminate on and the head sees exactly
    # the covariates. That keeps one code path instead of two.
    head = ProbeHead(
        embed_dim=1 if demo_only else meta["embed_dim"],
        num_classes=2,
        mlp_head=not args.linear_head,
        dropout=args.dropout,
        demo_dim=demo_dim,
    ).to(device)

    effective_batch = args.batch_size
    lr = args.blr * effective_batch / 256
    optimizer = LARS(head.parameters(), lr=lr, weight_decay=args.weight_decay)
    ema = EMAModel(head, decay=args.ema_decay) if args.ema_decay > 0 else None
    criterion = nn.CrossEntropyLoss()

    # The cache is small enough to sit on the GPU for the whole probe; moving
    # one subject at a time inside the step loop was the dominant cost.
    def features(index: int) -> torch.Tensor:
        if demo_only:
            return torch.ones(1, 1)
        return torch.from_numpy(reps[index])

    train_tensors = [features(i).to(device) for i in train_idx]
    val_tensors = [features(i).to(device) for i in val_idx]
    y_train_t = torch.from_numpy(y_train).to(device)
    demo_train = demo_val = None
    if demo_matrix is not None:
        demo_train = torch.from_numpy(demo_matrix[train_idx]).float().to(device)
        demo_val = torch.from_numpy(demo_matrix[val_idx]).float().to(device)

    steps_per_epoch = max(1, len(train_idx) // effective_batch)
    generator = torch.Generator().manual_seed(args.seed)

    for epoch in range(args.epochs):
        head.train()
        order = torch.randperm(len(train_idx), generator=generator)
        for step in range(steps_per_epoch):
            adjust_learning_rate(
                optimizer,
                epoch + step / steps_per_epoch,
                lr,
                args.epochs,
                args.warmup_epochs,
            )
            picks = order[step * effective_batch : (step + 1) * effective_batch]
            if len(picks) < 2:
                continue
            chosen = picks.to(device)
            tokens, mask = pad_bags([train_tensors[i] for i in picks.tolist()])
            targets = y_train_t[chosen]
            demo = None if demo_train is None else demo_train[chosen]
            loss = criterion(head(tokens.float(), mask, demo), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(head)

    def evaluate() -> float:
        head.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(val_tensors), effective_batch):
                tokens, mask = pad_bags(val_tensors[start : start + effective_batch])
                demo = None if demo_val is None else demo_val[start : start + effective_batch]
                logits = head(tokens.float(), mask, demo)
                probs.append(torch.softmax(logits, dim=-1)[:, 1].float().cpu())
        return float(roc_auc_score(y_val, torch.cat(probs).numpy()))

    def predictions() -> np.ndarray:
        head.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(val_tensors), effective_batch):
                tokens, mask = pad_bags(val_tensors[start : start + effective_batch])
                demo = None if demo_val is None else demo_val[start : start + effective_batch]
                logits = head(tokens.float(), mask, demo)
                probs.append(torch.softmax(logits, dim=-1)[:, 1].float().cpu())
        return torch.cat(probs).numpy()

    auroc = evaluate()
    auroc_ema = float("nan")
    per_cohort: dict[str, dict] = {}
    if ema is not None:
        original = ema.swap_in(head)
        auroc_ema = evaluate()
        scores = predictions()
        ema.swap_out(head, original)

        # Stratify by cohort. Label prevalence varies ~5x across cohorts here
        # (bwh 29% benzo-positive vs shhs1 5.6%), so a classifier that merely
        # recognises the recording site would score well without learning
        # anything about the disease. Within-cohort AUROC removes that path.
        cohorts = meta.get("datasets")
        if cohorts is not None:
            val_cohorts = [cohorts[i] for i in val_idx]
            for name in sorted(set(val_cohorts)):
                pick = np.array([c == name for c in val_cohorts])
                if pick.sum() < 20 or len(np.unique(y_val[pick])) < 2:
                    continue
                per_cohort[name] = {
                    "auroc": roc_auc_score(y_val[pick], scores[pick]),
                    "n": int(pick.sum()),
                    "pos": int(y_val[pick].sum()),
                }

    return {
        "disease": disease,
        "auroc": auroc,
        "auroc_ema": auroc_ema,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "pos_train": int(y_train.sum()),
        "pos_val": int(y_val.sum()),
        "per_cohort": per_cohort,
        "demographics": args.demographics,
        "demo_fields": list(demo_fields),
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_path, _ = ensure_cache(args, device)
    reps, _, meta = load_cache(cache_path)
    print(f"[cache] {len(reps)} subjects, dim={meta['embed_dim']}, tap={meta['tap']}")

    demo_fields: tuple[str, ...] = ()
    demo_matrix = None
    if args.demographics != "none":
        demo_fields = (
            ("age", "sex") if args.demographics == "age_sex" else FIELDS
        )
        table = load_demographics(args.demo_csv_root)
        demo_matrix, demo_stats = build_matrix(
            table, meta["datasets"], meta["uids"], demo_fields
        )
        print(
            f"[demo] {args.demographics}: fields={demo_fields} "
            f"rows={len(table)} coverage="
            + " ".join(f"{k}={100*v['coverage']:.1f}%" for k, v in demo_stats.items())
        )

    diseases = (
        list(ALL_DISEASES) if args.diseases == "all" else [d.strip() for d in args.diseases.split(",")]
    )
    results = []
    for index, disease in enumerate(diseases, 1):
        started = time.time()
        result = probe_one_disease(
            disease, reps, meta, args, device,
            demo_matrix=demo_matrix, demo_fields=demo_fields,
        )
        result["seconds"] = round(time.time() - started, 1)
        results.append(result)
        note = result.get("skipped", "")
        if result.get("per_cohort"):
            note += "  within-cohort: " + " ".join(
                f"{k}={v['auroc']:.3f}(n={v['n']},p={v['pos']})"
                for k, v in result["per_cohort"].items()
            )
        print(
            f"[{index:2d}/{len(diseases)}] {disease:32s} "
            f"auroc={result['auroc']:.4f} ema={result['auroc_ema']:.4f} "
            f"n={result['n_train']}/{result['n_val']} "
            f"pos={result['pos_train']}/{result['pos_val']} "
            f"{result['seconds']}s {note}",
            flush=True,
        )

    scored = [r["auroc_ema"] for r in results if not np.isnan(r["auroc_ema"])]
    summary = {
        "checkpoint": meta["checkpoint"],
        "step": meta["step"],
        "weights": meta["weights"],
        "tap": meta["tap"],
        "tap_t": meta["tap_t"],
        "var_split": meta["var_split"],
        "token_groups": meta["token_groups"],
        "mean_auroc_ema": float(np.mean(scored)) if scored else float("nan"),
        "n_diseases_scored": len(scored),
        "results": results,
    }
    name = f"probe_{meta['tap']}_{meta['weights']}_{meta['step']:06d}.json"
    (output_dir / name).write_text(json.dumps(summary, indent=2))
    print(f"\nmean AUROC (EMA) over {len(scored)} diseases: {summary['mean_auroc_ema']:.4f}")
    print(f"wrote {output_dir / name}")


if __name__ == "__main__":
    main()
