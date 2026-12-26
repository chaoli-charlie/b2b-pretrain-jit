#!/bin/bash
#SBATCH --job-name=b2b_jit_bench
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:30:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH -o scripts/output/b2b_jit_bench-%j.txt
#SBATCH -e scripts/output/b2b_jit_bench-%j.err
#SBATCH --account=mit_general
#SBATCH --qos=normal

# eager vs torch.compile at the production geometry, one GPU. Cannot run while a
# 4-GPU job holds the per-user GRES cap.
set -eo pipefail
source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
set -u
cd "${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}"
mkdir -p scripts/output
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
python scripts/bench_compile.py
