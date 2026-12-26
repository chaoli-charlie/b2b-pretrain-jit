#!/bin/bash
#SBATCH --job-name=b2b_jit_smoke
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:45:00
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH -o scripts/output/b2b_jit_smoke-%j.txt
#SBATCH -e scripts/output/b2b_jit_smoke-%j.err
#SBATCH --account=mit_general
#SBATCH --qos=normal

# Smoke test on GPU: 20 optimizer steps of the small model in configs/smoke.yaml,
# run twice, because the two phases fail in different ways.
#
#   Phase 1  single rank      -- the CUDA path: bf16 autocast, fused AdamW, the
#                                Euler sampler, preview rendering, validation.
#   Phase 2  two ranks (DDP)  -- ddp_find_unused_parameters=false, which activates
#                                freeze_known_unused_parameters() and static_graph.
#                                If any parameter outside that helper's list is
#                                genuinely unused, DDP raises "Expected to have
#                                finished reduction in the prior iteration" here
#                                rather than in a multi-day run.
#
# Phase 3 repeats phase 2 with find_unused_parameters=true, so a phase-2 failure is
# immediately attributable to the freeze list rather than to DDP setup in general.
set -eo pipefail

source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
set -u

REPO_DIR=${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}
cd "${REPO_DIR}"
mkdir -p scripts/output

export TOKENIZERS_PARALLELISM=false
SMOKE_ROOT=${SMOKE_ROOT:-/orcd/scratch/orcd/008/chaoli/b2b-jit}
mkdir -p "${SMOKE_ROOT}"

# SMOKE_EXTRA: optional extra overrides for every phase, e.g.
#   SMOKE_EXTRA="--set ecg_channel=ecg_scalograms --set dataroot=I0006"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl-${SLURM_JOB_ID:-0}}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'devices', torch.cuda.device_count())"

run_phase () {
  local label="$1"; shift
  echo "=================================================================="
  echo "PHASE ${label}"
  echo "=================================================================="
  "$@"
  echo "PHASE ${label}: OK"
}

run_phase "1/3 single-rank CUDA" \
  python -m b2b_jit.train --config configs/smoke.yaml --no-wandb ${SMOKE_EXTRA:-} \
    --set output_dir=${SMOKE_ROOT}/smoke-1rank

run_phase "2/3 DDP, frozen unused params (static_graph)" \
  torchrun --nproc_per_node=2 --nnodes=1 --master_port=$((29500 + RANDOM % 1000)) \
    -m b2b_jit.train --config configs/smoke.yaml --no-wandb ${SMOKE_EXTRA:-} \
    --set output_dir=${SMOKE_ROOT}/smoke-2rank-frozen \
    --set ddp_find_unused_parameters=false

run_phase "3/3 DDP, find_unused_parameters=true" \
  torchrun --nproc_per_node=2 --nnodes=1 --master_port=$((29500 + RANDOM % 1000)) \
    -m b2b_jit.train --config configs/smoke.yaml --no-wandb ${SMOKE_EXTRA:-} \
    --set output_dir=${SMOKE_ROOT}/smoke-2rank-findunused \
    --set ddp_find_unused_parameters=true

echo "ALL PHASES PASSED"
ls -la "${SMOKE_ROOT}/smoke-1rank/samples/" "${SMOKE_ROOT}/smoke-1rank/checkpoints/" 2>/dev/null || true
