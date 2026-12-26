#!/bin/bash
# Multi-GPU pretraining on one node.  Resumes automatically from the newest
# checkpoint in output_dir (auto_resume defaults to true).
set -euo pipefail

REPO_DIR=${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}
CONFIG=${CONFIG:-configs/pretrain_shhs1.yaml}
NPROC_PER_NODE=${NPROC_PER_NODE:-4}

cd "${REPO_DIR}"

master_port=$((29500 + RANDOM % 1000))
torchrun \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --nnodes=1 \
  --node_rank=0 \
  --master_port="${master_port}" \
  -m b2b_jit.train --config "${CONFIG}" "$@"
