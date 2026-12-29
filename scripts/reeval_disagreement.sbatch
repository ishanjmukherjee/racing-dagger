#!/bin/bash
# Re-evaluate saved policies with per-step disagreement recording, as a job array.
#
# PLAN lists run directories, one per line. Each array task takes every N-th
# line and runs one process per core; see scripts/reeval_disagreement.py.
# The run directories must be on disk (scripts/fetch_runs.py for archived sweeps).
# From the repository root:
#   ls -d outputs/sweep_h200/{bc,dagger}_* | grep -v '\.log$' > outputs/reeval_plan.txt
#   sbatch --array=0-19 --cpus-per-task=16 --export=ALL,PLAN=outputs/reeval_plan.txt \
#     scripts/reeval_disagreement.sbatch
# REEVAL_ARGS is passed on, e.g. REEVAL_ARGS="--laps 4 --name disagreement_4laps.npz".

#SBATCH --job-name=reeval-disagreement
#SBATCH --partition=cpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=1G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/reeval_disagreement.py "${PLAN:?set PLAN to a file of run directories}" ${REEVAL_ARGS:-}
