#!/bin/bash
#SBATCH --job-name=b2b_jit_all
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -t 2-00:00:00
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
# Any 4-GPU node, not l40s only: pinning the type left us queued behind ~78 busy
# l40s nodes while a100/h100/h200 capacity sat available, and on this Slurm an
# in-script --gres wins over the command line, so it has to be changed here.
# Memory check before widening further: the patch256 geometry peaks at 14.2 GB
# (26 GB with compiled LPIPS) and fits any card in this partition. The 512-token
# configs peak at 35.5 GB, which is tight on a 40 GB A100 -- for those, pass
# --gres=gpu:l40s:4 (or h100/h200) on the sbatch command line.
#SBATCH --cpus-per-task=48
#SBATCH -o scripts/output/b2b_jit_all-%j.txt
#SBATCH -e scripts/output/b2b_jit_all-%j.err
#SBATCH --account=mit_general
#SBATCH --qos=normal
#SBATCH --requeue

# Full b2b training set (17,424 recordings, 12 datasets, fold allds/0 held out),
# 800 epochs = 54,400 steps at global batch 256 on 4 GPUs.
#
# Preemption handling: --requeue restarts this same job id, and auto_resume (on by
# default) picks up output_dir/checkpoints/checkpoint_*.pt, so no wrapper is needed.
# resume_ckpt_every bounds the work lost per preemption.
#
# --mem=256G is deliberate, not padding: the dataset is ~61 GB and each recording is
# re-read every epoch, so the cgroup needs room to hold it in page cache. Cold reads
# cost 590 ms/window vs 78 ms warm.
set -eo pipefail

# Progress markers. A stalled start used to leave a 0-byte log, which made it
# impossible to tell whether it hung on $HOME, on conda, or on the network.
echo "[boot] host=$(hostname) job=${SLURM_JOB_ID:-none} $(date -Is)"
source "${CONDA_BASE:-/home/chaoli/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-fresco}"
set -u
echo "[boot] conda env active: ${CONDA_PREFIX:-unknown}"

REPO_DIR=${REPO_DIR:-/home/chaoli/b2b-pretrain-jit}
CONFIG=${CONFIG:-configs/pretrain_all.yaml}
cd "${REPO_DIR}"
mkdir -p scripts/output

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl-${SLURM_JOB_ID:-0}}"

# ---------------------------------------------------------------------------
# wandb
# ---------------------------------------------------------------------------
# Everything wandb writes goes to scratch. By default it would create ./wandb/ in
# the repo (i.e. $HOME, 200 GB quota) and cache under ~/.cache -- a long run with
# image logging is not small.
# Node-local, NOT scratch. Three GPU nodes wedged in uninterruptible I/O during
# startup while wandb.Api() touched WANDB_CACHE_DIR/WANDB_CONFIG_DIR on scratch;
# timeout cannot kill a D-state process, so the jobs burned their whole walltime.
# The run id lives in output_dir (project filesystem), so a node-local wandb dir
# still resumes the same run.
WANDB_ROOT=${WANDB_ROOT:-${TMPDIR:-/tmp}/wandb-${SLURM_JOB_ID:-0}}
mkdir -p "${WANDB_ROOT}"
export WANDB_DIR="${WANDB_ROOT}"
export WANDB_CACHE_DIR="${WANDB_ROOT}/cache"
export WANDB_CONFIG_DIR="${WANDB_ROOT}/config"
# Don't let a slow wandb handshake hold the GPUs hostage; train.py treats a failed
# init as non-fatal and carries on without logging.
export WANDB_INIT_TIMEOUT=${WANDB_INIT_TIMEOUT:-120}

# Fail fast on missing credentials rather than discovering it after the first
# checkpoint. train.py also accepts wandb_api_key_file in the config.
echo "[boot] checking wandb credentials"
if ! timeout 120 python -c "import wandb, sys; sys.exit(0 if wandb.api.api_key else 1)" 2>/dev/null; then
  echo "ERROR: no wandb credentials found (~/.netrc or WANDB_API_KEY). Either run" >&2
  echo "       'wandb login', or launch with --no-wandb to train without logging." >&2
  exit 1
fi

# Online logging is required for this run: metrics must land in the web UI live.
# No offline fallback -- an unreachable API is a startup failure, not a silent
# downgrade, because discovering 800 unlogged epochs later is worse.
export WANDB_MODE=online

# End-to-end preflight from THIS node: an authenticated API call proves both the
# credentials and egress, which a plain curl does not.
echo "[boot] wandb preflight (bounded to 120 s)"
if ! timeout 120 python - <<'PREFLIGHT'
import sys
import wandb
try:
    viewer = wandb.Api(timeout=30).viewer
except Exception as exc:                      # noqa: BLE001 - report any failure
    print(f"wandb preflight FAILED: {exc}", file=sys.stderr)
    sys.exit(1)
print(f"wandb preflight OK: authenticated as {viewer.username} "
      f"(entity {viewer.entity})")
PREFLIGHT
then
  status=$?
  if [ "${status}" = "124" ]; then
    echo "ERROR: wandb preflight TIMED OUT after 120 s on $(hostname)." >&2
    echo "       The node is most likely without outbound network; a blocking DNS" >&2
    echo "       lookup would otherwise stall the job at zero CPU for its whole" >&2
    echo "       walltime. Resubmit (it will land elsewhere) or use --no-wandb." >&2
    exit 1
  fi
  echo "ERROR: cannot reach wandb from $(hostname) with working credentials." >&2
  echo "       This run requires live logging, so it is aborting instead of" >&2
  echo "       training unlogged. To train without wandb anyway, relaunch with" >&2
  echo "       --no-wandb (metrics still go to the JSON log in output_dir)." >&2
  exit 1
fi
echo "wandb: mode=${WANDB_MODE} dir=${WANDB_DIR} project/run from ${CONFIG}"
# The run id is persisted to output_dir/wandb_run_id.txt by train.py and reused with
# resume='allow', so a requeue continues the SAME wandb run instead of starting a new
# one. Metrics use a custom "step" x-axis so replayed steps after a preemption are
# not dropped.

echo "[boot] querying GPUs"
timeout 60 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || {
  echo "ERROR: nvidia-smi timed out - GPU or driver is wedged on $(hostname)" >&2
  exit 1
}
python -c "import torch; print('[boot] torch', torch.__version__, 'devices', torch.cuda.device_count())"
echo "[boot] launching torchrun $(date -Is)"

srun_port=$((29500 + RANDOM % 1000))
torchrun \
  --nproc_per_node=4 \
  --nnodes=1 \
  --node_rank=0 \
  --master_port="${srun_port}" \
  -m b2b_jit.train --config "${CONFIG}" "$@"

exit $?
