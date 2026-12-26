#!/bin/bash
#SBATCH --job-name=b2b_jit_wandb
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:15:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH -o scripts/output/b2b_jit_wandb-%j.txt
#SBATCH -e scripts/output/b2b_jit_wandb-%j.err
#SBATCH --account=mit_general
#SBATCH --qos=normal

# Proves live online wandb logging from a COMPUTE node, which is where egress can
# differ from the login node. Runs the 20-step smoke config with logging required,
# so it exercises every log site: per-step scalars, validation metrics, and the
# sample-preview images. Fails the job if anything about wandb does not work.
set -eo pipefail
source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
set -u

cd "${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}"
mkdir -p scripts/output

WANDB_ROOT=${WANDB_ROOT:-/orcd/scratch/orcd/008/chaoli/b2b-jit/wandb}
mkdir -p "${WANDB_ROOT}"
export WANDB_DIR="${WANDB_ROOT}"
export WANDB_CACHE_DIR="${WANDB_ROOT}/cache"
export WANDB_CONFIG_DIR="${WANDB_ROOT}/config"
export WANDB_MODE=online
export WANDB_INIT_TIMEOUT=120
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl-${SLURM_JOB_ID:-0}}"

echo "host: $(hostname)"
python - <<'PREFLIGHT'
import sys
import wandb
try:
    viewer = wandb.Api(timeout=30).viewer
except Exception as exc:
    print(f"wandb preflight FAILED from compute node: {exc}", file=sys.stderr)
    sys.exit(1)
print(f"wandb preflight OK: authenticated as {viewer.username} (entity {viewer.entity})")
PREFLIGHT

python -m b2b_jit.train --config configs/smoke.yaml \
  --set wandb_enabled=true \
  --set wandb_required=true \
  --set run_name=wandb-online-check \
  --set output_dir="${WANDB_ROOT}/../wandb-check"

echo "WANDB ONLINE CHECK PASSED"
