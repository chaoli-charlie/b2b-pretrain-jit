#!/bin/bash
# Variant A WITH LPIPS: (32, 16) EEG patch -> 256 EEG tokens (512 total sequence),
# pca_channels 512 so the patch embedding stays full rank, and the same LPIPS term
# as the run it is meant to be compared against (weight 0.1, t_threshold 0.1).
#
# Identical to configs/pretrain_all_lpips.yaml in every other respect -- same
# data and fold, global batch 256, lr 1.5e-4, wd 0.05, 800 epochs, EMA 0.9998,
# guidance 1.0, full-fold validation -- so the patch size is the only variable.
#
#   scripts/submit_patch256.sh                                    # LPIPS + patch256
#   CONFIG=configs/pretrain_all_patch256.yaml scripts/submit_patch256.sh   # no LPIPS
#   scripts/submit_patch256.sh --set num_steps=2000               # overrides pass through
set -euo pipefail
cd "${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}"
# Widen the node pool relative to the launcher's l40s pin. The patch256 geometry
# peaks at 14.2 GB (26 GB with compiled LPIPS) rather than the 512-token config's
# 35.5 GB, so any 4-GPU node in this partition fits -- including a100:4/8, h100
# and h200, where the l40s-only pin was leaving us queued behind ~78 busy nodes
# for the sake of one idle one. cpus-per-task drops to 32 so the 40-core a100:4
# nodes qualify too; data loading costs ~0.009 s/step from the cache, so 8
# workers per rank is ample.
CONFIG=${CONFIG:-configs/pretrain_all_lpips_patch256.yaml} \
  exec sbatch --exclude=${EXCLUDE_NODES:-node3507,node4203,node4204} \
  --gres=${GRES:-gpu:4} --cpus-per-task=${CPUS:-32} \
  scripts/engaging_pretrain_all.sh --set num_workers=8 "$@"
