#!/bin/bash
#SBATCH --job-name=b2b_jit_sweep
#SBATCH -p mit_normal_gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 02:00:00
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH -o scripts/output/b2b_jit_sweep-%j.txt
#SBATCH -e scripts/output/b2b_jit_sweep-%j.err
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=normal

# Does guidance help or hurt fidelity, and do more sampler steps sharpen anything?
# Both questions on the finished baseline checkpoint, eval-only.
#
# 1 GPU under the `normal` QoS so this runs alongside 4-GPU training on
# mit_preemptable. A fixed subset of validation batches keeps each cell to a few
# minutes; the subset is deterministic, so cells are directly comparable.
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

CKPT=${CKPT:-/orcd/data/dinaktbi/001/b2b/output_dir/b2b-jit-allds-fold0/checkpoints/checkpoint_054400.pt}
ROOT=${ROOT:-/orcd/data/dinaktbi/001/b2b/output_dir/b2b-jit-sweep}
BATCHES=${BATCHES:-24}

for g in 1.0 1.5 2.0 3.0; do
  echo "=================== guidance=${g} steps=32"
  python scripts/evaluate_checkpoint.py --config configs/pretrain_all.yaml \
    --checkpoint "${CKPT}" --out "${ROOT}/g${g}_s32" \
    --eval-batches "${BATCHES}" --guidance "${g}" --steps 32
done
for s in ${STEP_SWEEP:-100}; do
  echo "=================== guidance=1.0 steps=${s}"
  python scripts/evaluate_checkpoint.py --config configs/pretrain_all.yaml \
    --checkpoint "${CKPT}" --out "${ROOT}/g1.0_s${s}" \
    --eval-batches "${BATCHES}" --guidance 1.0 --steps "${s}"
done
echo "SWEEP DONE"
