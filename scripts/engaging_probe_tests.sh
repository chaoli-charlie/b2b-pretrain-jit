#!/bin/bash
#SBATCH -J b2b_jit_probe_tests
#SBATCH -p mit_quicktest
#SBATCH -t 00:14:00
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -o scripts/output/probe_tests-%j.txt
#SBATCH -e scripts/output/probe_tests-%j.err

# The CPU test suite, run on a compute node. The login node is shared and
# routinely memory-pressured, which kills a torch-importing pytest run.
# No `set -u`: conda's MKL activate hook reads MKL_INTERFACE_LAYER unguarded.
set -eo pipefail
source /home/chaoli/miniconda3/etc/profile.d/conda.sh
conda activate fresco
cd /home/chaoli/b2b-pretrain-jit
export OMP_NUM_THREADS=4
python -m pytest "${@:-tests/test_probe.py}" -q -p no:cacheprovider
