#!/bin/bash
#SBATCH --job-name=b2b_jit_batch
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:20:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH -o scripts/output/b2b_jit_batch-%j.txt
#SBATCH -e scripts/output/b2b_jit_batch-%j.err
#SBATCH --account=mit_general
#SBATCH --qos=normal

# Largest micro_batch_size that fits at grad_accum_steps=1, production model size.
# Untyped --gres so it schedules on whatever is free; the script fits activation
# memory per sample and extrapolates to the other GPU sizes on the cluster.
set -eo pipefail
source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
set -u
cd "${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}"
mkdir -p scripts/output
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# b2b_jit is not pip-installed in the shared env, and running a script inside
# scripts/ puts that directory on sys.path instead of the repo root.
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
python scripts/batch_probe.py
