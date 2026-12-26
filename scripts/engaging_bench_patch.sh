#!/bin/bash
#SBATCH --job-name=b2b_jit_pbench
#SBATCH -p mit_normal_gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:40:00
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH -o scripts/output/b2b_jit_pbench-%j.txt
#SBATCH -e scripts/output/b2b_jit_pbench-%j.err
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=normal

# Single GPU under the `normal` QoS (cap: 2 GPUs / 32 CPUs), so this runs
# alongside a 4-GPU training job on mit_preemptable without competing for its
# QoS budget, and without touching the mit_amf_advanced_gpu allowance.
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

python scripts/bench_patch.py
echo "PATCH BENCH DONE"
