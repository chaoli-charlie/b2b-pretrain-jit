#!/bin/bash
#SBATCH --job-name=b2b_jit_probe
#SBATCH -p mit_normal_gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 04:00:00
#SBATCH --mem=192G
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH -o scripts/output/b2b_jit_probe-%j.txt
#SBATCH -e scripts/output/b2b_jit_probe-%j.err
#SBATCH --account=mit_amf_advanced_gpu
#SBATCH --qos=normal

# Downstream disease probe for one checkpoint. Single GPU under the `normal`
# QoS (cap: 2 GPUs / 32 CPUs), so it runs alongside a 4-GPU training job on
# mit_preemptable without competing for that QoS budget.
#
#   CKPT=/path/to/checkpoint_100000.pt sbatch scripts/engaging_probe.sh
#
# VAR_SPLIT must be the fold the checkpoint was PRETRAINED with, or the probe's
# validation subjects were in its training set. There is no default here on
# purpose -- the runner script's allds/0 default is wrong for the hspfold runs.
set -eo pipefail
echo "[boot] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date -Is)"
source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
cd /home/chaoli/b2b-pretrain-jit
export PYTHONPATH=/home/chaoli/b2b-pretrain-jit
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-${SLURM_JOB_ID:-0}"

CKPT="${CKPT:?set CKPT=/path/to/checkpoint_XXXXXX.pt}"
echo "[boot] checkpoint : ${CKPT}"
echo "[boot] fold       : ${VAR_SPLIT:-allds_w_hsp_4fold_v3/0}"
echo "[boot] tap        : ${TAP:-joint_breath} weights=${WEIGHTS:-ema}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

CKPT="${CKPT}" \
GPU=0 \
VAR_SPLIT="${VAR_SPLIT:-allds_w_hsp_4fold_v3/0}" \
TAP="${TAP:-joint_breath}" \
WEIGHTS="${WEIGHTS:-ema}" \
DISEASES="${DISEASES:-all}" \
DEMOGRAPHICS="${DEMOGRAPHICS:-none}" \
LABEL_CSV="${LABEL_CSV:-/orcd/data/dinaktbi/001/b2b/vars_of_interest_8/disease_labels_expanded.csv}" \
NUM_WORKERS="${NUM_WORKERS:-16}" \
EXTRACT_BATCH="${EXTRACT_BATCH:-16}" \
  bash scripts/probe_allds_hsp_fold0_mlp_firststage_alllabels.sh "$@"
