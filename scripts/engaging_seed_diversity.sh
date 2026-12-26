#!/bin/bash
#SBATCH --job-name=b2b_jit_seed
#SBATCH -p mit_normal_gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:30:00
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH -o scripts/output/b2b_jit_seed-%j.txt
#SBATCH -e scripts/output/b2b_jit_seed-%j.err
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=normal

# Is seed-to-seed variation usable as data augmentation, or is it a noise layer?
# Loops sampler-step settings in one job, same shape as the other 1-GPU probes.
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

for s in ${STEPS_LIST:-1 4 32}; do
  echo "=================== seed diversity steps=${s}"
  python scripts/seed_diversity.py \
    --config "${CONFIG:-configs/pretrain_all.yaml}" \
    --checkpoint "${CKPT:?set CKPT to the checkpoint path}" \
    --windows "${WINDOWS:-64}" --seeds "${SEEDS:-4}" --steps "${s}" \
    --out "${OUT_DIR:-scripts/output}/seed_div-${SLURM_JOB_ID:-local}-s${s}.json" \
    "$@"
done
echo "SEED DIVERSITY DONE"
