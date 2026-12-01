#!/bin/bash
# BC vs. DAgger exchange-rate sweep, spread over a Slurm job array.
#
# Grid: method {bc, dagger} x track width {8, 3, 2} m x label budget
# {3k, 10k, 30k, 100k} x seed {0..4} = 120 runs, with 6 m turns and zero
# steering noise. Every run is a single-threaded process on its own core.
# The command list is built the same way in every array task, and task k
# runs commands k, k + N, k + 2N, ... where N is the array size, all at once
# on its own cores. DAgger and BC commands are listed so each task gets an
# equal share of both, and tasks finish at about the same time.
#
# Wall time is set by the slowest single run, not by core count: a DAgger run
# trains 10 networks one after another. A run whose report.json already exists
# is skipped, so resubmitting resumes an interrupted sweep.
#
# Prerequisite: `uv sync --frozen` has been run in the repository. Submit from
# the repository root with 20 tasks of 6 cores (120 cores for 120 runs):
#   sbatch --array=0-19 --cpus-per-task=6 scripts/sweep_bc_dagger.sbatch
# Override the output directory with OUT=... sbatch ...

#SBATCH --job-name=bc-dagger-sweep
#SBATCH --partition=cpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=3G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
OUT=${OUT:-outputs/sweep_bc_dagger}
TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASKS=${SLURM_ARRAY_TASK_COUNT:-1}
JOBS=${SLURM_CPUS_PER_TASK:-6}
PY=.venv/bin/python
export CUDA_VISIBLE_DEVICES=""   # CPU-only runs; keeps PyTorch from probing the node's GPUs
mkdir -p "$OUT"
if [[ $TASK == 0 ]]; then
  { git rev-parse HEAD; git status --short; git diff; } > "$OUT/code_version.txt" 2>&1 || true
fi

declare -A TRACKS=([8]=data/tracks [3]=data/tracks_w3 [2]=data/tracks_w2)
all=()
for method in dagger bc; do
  for labels in 100000 30000 10000 3000; do
    for width in 8 3 2; do
      for seed in 0 1 2 3 4; do
        all+=("$method $width $labels $seed")
      done
    done
  done
done

commands=()
for ((i = TASK; i < ${#all[@]}; i += NTASKS)); do
  read -r method width labels seed <<< "${all[$i]}"
  run="$OUT/${method}_w${width}_N${labels}_seed${seed}"
  [[ -f "$run/report.json" ]] && continue
  module=$([[ $method == bc ]] && echo train || echo dagger)
  commands+=("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -m racing_dagger.$module \
--tracks-dir ${TRACKS[$width]} --labels $labels --seed $seed --out $run > $run.log 2>&1 \
&& echo \"\$(date +%T) done $run\" || echo \"\$(date +%T) FAILED $run\"")
done

echo "$(date) task $TASK of $NTASKS on $(hostname): ${#commands[@]} runs, $JOBS at a time"
if (( ${#commands[@]} )); then
  printf '%s\0' "${commands[@]}" | xargs -0 -n 1 -P "$JOBS" bash -c
fi
echo "$(date) task $TASK finished"
