#!/bin/bash
set -euo pipefail

# Downstream disease probe for a b2b-jit first-stage (pretrained diffusion)
# checkpoint, swept across all 32 label columns.
#
#   CKPT=/orcd/data/dinaktbi/001/b2b/output_dir/<run>/checkpoints/checkpoint_054400.pt \
#   GPU=0 \
#   bash scripts/probe_allds_hsp_fold0_mlp_firststage_alllabels.sh
#
# Mirrors scripts/linprobe/v7_recipe_all_diseases in b2b-pretrain-charlie:
# attention MIL pooling over a whole night, BN-whitened 2-layer MLP head with
# dropout 0.4, LARS at blr 0.1, weight decay 1e-4, 75 epochs / 10 warmup, EMA
# 0.995 for the reported number, per-disease validation AUROC.
#
# VAR_SPLIT defaults to allds/0 -- the fold the b2b-jit runs were pretrained
# with.  Probing on allds_w_hsp_4fold_v3/0 instead would put subjects that were
# in b2b-jit's PRETRAINING set into the probe's validation set, so only switch
# to it when probing a checkpoint that was itself pretrained on that fold.
# (The HSP recordings carry no rows in disease_labels.csv, so the labelled pool
# is nearly the same either way; what changes is where the fold boundary sits.)

CKPT="${CKPT:?set CKPT=/path/to/checkpoint_XXXXXX.pt}"
GPU="${GPU:-0}"
TAP="${TAP:-joint_breath}"
WEIGHTS="${WEIGHTS:-ema}"
VAR_SPLIT="${VAR_SPLIT:-allds/0}"
DISEASES="${DISEASES:-all}"
TOKEN_GROUPS="${TOKEN_GROUPS:-16}"
DEMOGRAPHICS="${DEMOGRAPHICS:-none}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EXTRACT_BATCH="${EXTRACT_BATCH:-8}"
LABEL_CSV="${LABEL_CSV:-/orcd/data/dinaktbi/001/b2b/vars_of_interest_8/disease_labels_expanded.csv}"
SPLIT_ROOT="${SPLIT_ROOT:-/orcd/data/dinaktbi/001/b2b/vars_of_interest_8}"

run_name="$(basename "$(dirname "$(dirname "${CKPT}")")")"
OUTPUT_DIR="${OUTPUT_DIR:-/orcd/data/dinaktbi/001/b2b/output_dir/probe/${run_name}}"
CACHE_DIR="${CACHE_DIR:-/orcd/data/dinaktbi/001/b2b/output_dir/probe/cache}"

echo "[probe] checkpoint : ${CKPT}"
echo "[probe] tap        : ${TAP} (weights=${WEIGHTS})"
echo "[probe] fold       : ${VAR_SPLIT}"
echo "[probe] output     : ${OUTPUT_DIR}"

cd "$(dirname "$0")/.."

CUDA_VISIBLE_DEVICES="${GPU}" python -m b2b_jit.probe.main \
  --checkpoint "${CKPT}" \
  --weights "${WEIGHTS}" \
  --tap "${TAP}" \
  --tap-t 0.0 \
  --diseases "${DISEASES}" \
  --label-csv "${LABEL_CSV}" \
  --split-root "${SPLIT_ROOT}" \
  --var-split "${VAR_SPLIT}" \
  --token-groups "${TOKEN_GROUPS}" \
  --demographics "${DEMOGRAPHICS}" \
  --extract-batch-subjects "${EXTRACT_BATCH}" \
  --num-workers "${NUM_WORKERS}" \
  --epochs 75 \
  --warmup-epochs 10 \
  --batch-size 128 \
  --blr 0.1 \
  --weight-decay 1e-4 \
  --ema-decay 0.995 \
  --dropout 0.4 \
  --output-dir "${OUTPUT_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  "$@"
