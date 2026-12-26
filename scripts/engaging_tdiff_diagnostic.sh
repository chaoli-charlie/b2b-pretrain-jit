#!/bin/bash
#SBATCH --job-name=b2b_jit_tdiff
#SBATCH -p mit_normal_gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 01:00:00
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH -o scripts/output/b2b_jit_tdiff-%j.txt
#SBATCH -e scripts/output/b2b_jit_tdiff-%j.err
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=normal

# Decides whether the first-difference (tdiff) term is worth a training run at
# all: it measures on SAMPLES the statistic the term optimises on pred_x0.
# Same single-GPU `normal` QoS shape as engaging_evaluate.sh, so it can run
# beside a 4-GPU preemptable training job.
#
#   CKPT=/orcd/data/dinaktbi/001/b2b/output_dir/b2b-jit-allds-fold0-lpips0p05-corr-patch256/checkpoints/checkpoint_054400.pt \
#   CONFIG=configs/pretrain_all_lpips_corr_patch256.yaml \
#     sbatch scripts/engaging_tdiff_diagnostic.sh
#
# Extra flags pass through: --windows 512, --guidance 1.5, --weights raw, ...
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

# STEPS_LIST loops the sampler-step count in one job, so "is a 4-step output
# blurrier than a 32-step one?" is one submission rather than three. 0 = leave
# the config's own eval_sampling_steps alone.
for s in ${STEPS_LIST:-0}; do
  extra=()
  tag=""
  if [ "${s}" != "0" ]; then extra=(--steps "${s}"); tag="-s${s}"; fi
  echo "=================== tdiff diagnostic steps=${s}"
  python scripts/tdiff_diagnostic.py \
    --config "${CONFIG:-configs/pretrain_all_lpips_corr_patch256.yaml}" \
    --checkpoint "${CKPT:?set CKPT to the checkpoint path}" \
    --windows "${WINDOWS:-256}" \
    --out "${OUT_DIR:-scripts/output}/tdiff_diag-${SLURM_JOB_ID:-local}${tag}.json" \
    "${extra[@]}" "$@"
done
echo "TDIFF DIAGNOSTIC DONE"
