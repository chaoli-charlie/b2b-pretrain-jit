#!/bin/bash
#SBATCH --job-name=b2b_jit_cache
#SBATCH -p mit_normal
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=48
#SBATCH -o scripts/output/b2b_jit_cache-%j.txt
#SBATCH -e scripts/output/b2b_jit_cache-%j.err
#SBATCH --account=mit_amf_advanced_cpu
#SBATCH --qos=mit_amf_advanced_cpu

# CPU-only: precompute the motion-normalised breathing trace per recording.
# Deliberately not a GPU job, so it can run alongside training without competing
# for the per-user GPU cap.
set -eo pipefail
source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
set -u
cd "${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}"
mkdir -p scripts/output
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
# CACHE_EXTRA: extra flags, e.g. "--only val --cache-dir /path". WORKERS: pool size.
python scripts/cache_breathing.py --config "${CONFIG:-configs/pretrain_all.yaml}" --workers "${WORKERS:-48}" ${CACHE_EXTRA:-}
