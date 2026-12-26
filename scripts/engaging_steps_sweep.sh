#!/bin/bash
#SBATCH --job-name=b2b_jit_steps
#SBATCH -p mit_normal_gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 02:00:00
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH -o scripts/output/b2b_jit_steps-%j.txt
#SBATCH -e scripts/output/b2b_jit_steps-%j.err
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=normal

# How many Euler steps are actually optimal? engaging_guidance_sweep.sh only
# established 32 < 100, which is backwards for an ODE solver and is explained by
# the clamp_min(0.05) in sampling.py:74 leaving part of the initial noise in the
# output. That clamp binds only when 1 - t < 0.05 on some step, i.e. only when
# steps > 20, and the predicted leftover-noise fraction is:
#
#   steps <= 20   0.000%      (clamp never binds; the solver lands exactly on x0)
#   steps 24      0.694%
#   steps 32      1.172%      <- the current default
#   steps 48      1.418%
#   steps 64      1.523%
#   steps 100     1.638%      <- measured worse than 32, consistent
#
# So this sweep brackets 20 on both sides. Two outcomes worth distinguishing:
# quality peaks at or just under 20 and degrades above it (the clamp is the whole
# story, and the fix is a few lines), or it peaks somewhere above 20 anyway
# (discretisation error dominates and the leftover noise is second order).
#
# Same 1-GPU `normal` QoS shape as the guidance sweep, same fixed batch subset,
# guidance pinned at 1.0 (already established as best), so cells are directly
# comparable to each other AND to that job's numbers.
set -eo pipefail
echo "[boot] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date -Is)"
source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
set -u
cd "${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}"
mkdir -p scripts/output
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl-${SLURM_JOB_ID:-0}}"
timeout 60 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

CKPT=${CKPT:-/orcd/data/dinaktbi/001/b2b/output_dir/b2b-jit-allds-fold0/checkpoints/checkpoint_054400.pt}
CONFIG=${CONFIG:-configs/pretrain_all.yaml}
ROOT=${ROOT:-/orcd/data/dinaktbi/001/b2b/output_dir/b2b-jit-steps-sweep}
BATCHES=${BATCHES:-24}

for s in ${STEP_SWEEP:-4 8 12 16 20 24 32 48 64}; do
  echo "=================== guidance=1.0 steps=${s}"
  python scripts/evaluate_checkpoint.py --config "${CONFIG}" \
    --checkpoint "${CKPT}" --out "${ROOT}/g1.0_s${s}" \
    --eval-batches "${BATCHES}" --guidance 1.0 --steps "${s}"
done
echo "STEPS SWEEP DONE"
