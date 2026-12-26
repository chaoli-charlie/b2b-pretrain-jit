#!/bin/bash
#SBATCH --job-name=b2b_jit_resume
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 00:45:00
#SBATCH --mem=192G
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH -o scripts/output/b2b_jit_resume-%j.txt
#SBATCH -e scripts/output/b2b_jit_resume-%j.err
#SBATCH --account=mit_general
#SBATCH --qos=normal

# Two questions this job answers:
#
#  A. Does resume actually work across a process restart?  Four variants, because
#     they fail differently:
#       A1  1 rank  -> 10 steps, then restart and run to 20   (rng=restored)
#       A2  2 ranks -> 10 steps, then restart and run to 20   (rng=restored, DDP)
#       A3  resume a 2-rank checkpoint with 1 rank            (world-size mismatch
#                                                              -> rng=reseeded path)
#       A4  uninterrupted 20-step reference, to compare the post-resume loss
#           trajectory against A1's
#
#  B. What does a production-config step actually cost on 4 GPUs?  60 steps of
#     configs/pretrain_shhs1.yaml at 4 ranks, with the JSON log's data_s/train_s
#     split showing whether the run is data- or compute-bound.  One checkpoint
#     save lands at step 50 so its cost is visible too.
set -eo pipefail

source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
set -u

REPO_DIR=${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}
cd "${REPO_DIR}"
mkdir -p scripts/output

ROOT=${ROOT:-/orcd/scratch/orcd/008/chaoli/b2b-jit/resume-$SLURM_JOB_ID}
mkdir -p "${ROOT}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl-${SLURM_JOB_ID:-0}}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'devices', torch.cuda.device_count())"

SMOKE="--config configs/smoke.yaml --no-wandb --set resume_ckpt_every=5 --set ckpt_every=0 \
       --set sample_every=0 --set eval_every=0 --set num_workers=2 --set save_keep=5"

banner () { echo; echo "=================================================================="; echo "$1"; echo "=================================================================="; }

banner "A1a 1-rank: fresh run to step 10"
python -m b2b_jit.train $SMOKE --set num_steps=10 --set output_dir="${ROOT}/a1"

banner "A1b 1-rank: RESTART, resume to step 20"
python -m b2b_jit.train $SMOKE --set num_steps=20 --set output_dir="${ROOT}/a1"

banner "A2a 2-rank: fresh run to step 10"
torchrun --nproc_per_node=2 --master_port=$((29500 + RANDOM % 500)) \
  -m b2b_jit.train $SMOKE --set num_steps=10 --set output_dir="${ROOT}/a2"

banner "A2b 2-rank: RESTART, resume to step 20"
torchrun --nproc_per_node=2 --master_port=$((29500 + RANDOM % 500)) \
  -m b2b_jit.train $SMOKE --set num_steps=20 --set output_dir="${ROOT}/a2"

banner "A3 1-rank resuming the 2-rank checkpoint (expect rng=reseeded)"
cp -r "${ROOT}/a2" "${ROOT}/a3"
python -m b2b_jit.train $SMOKE --set num_steps=25 --set output_dir="${ROOT}/a3"

banner "A4 1-rank uninterrupted reference run to step 20"
python -m b2b_jit.train $SMOKE --set num_steps=20 --set output_dir="${ROOT}/a4"

banner "B production config, 4 ranks, 60 steps (throughput)"
torchrun --nproc_per_node=4 --master_port=$((29500 + RANDOM % 500)) \
  -m b2b_jit.train --config configs/pretrain_shhs1.yaml --no-wandb \
    --set num_steps=60 --set log_every=10 --set sample_every=0 --set eval_every=0 \
    --set ckpt_every=0 --set resume_ckpt_every=50 --set num_workers=8 \
    --set output_dir="${ROOT}/throughput"

banner "RESULTS"
echo "--- resume lines (expect restored / restored / reseeded) ---"
grep -h "\[resume\]" scripts/output/b2b_jit_resume-${SLURM_JOB_ID}.txt || echo "NONE FOUND"
echo "--- checkpoints written ---"
for d in a1 a2 a3 a4 throughput; do echo -n "$d: "; ls "${ROOT}/$d/checkpoints" 2>/dev/null | tr '\n' ' '; echo; done
du -sh "${ROOT}"/* 2>/dev/null
echo "ALL PHASES PASSED"
