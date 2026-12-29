#!/bin/bash
# BC vs. DAgger exchange-rate sweep, spread over a Slurm job array.
#
# Runs the lines of a plan file written by scripts/plan_sweep.sh, each
# "method width labels seed [outdir [extra args...]]". A line's outdir, if
# given, replaces OUT for that run, and its extra arguments are added to the
# run's command line after EXTRA_ARGS. Every run is a single-threaded process on its
# own core. Array task k runs lines k, k + N, k + 2N, ... where N is the array
# size, all at once on its own cores, so the plan should have at most
# N x cpus-per-task lines for everything to run in one wave. Wall time is set
# by the slowest single run: a DAgger run trains 10 networks one after
# another. A run that already has a report, in its own directory or in
# the sweep's reports.jsonl.gz, is skipped, so resubmitting the same plan resumes
# an interrupted sweep.
#
# Width 8 m reads data/tracks; any other width w reads data/tracks_w<w>.
# EXTRA_ARGS is appended to every run's command line, e.g.
# EXTRA_ARGS="--horizon 200" for 200-step data-collection rollouts.
#
# Prerequisite: `uv sync --frozen` has been run in the repository. From the
# repository root:
#   WIDTHS="8 3 2.5 2" BUDGETS="1000 2000 3000 10000 30000 100000" \
#     scripts/plan_sweep.sh > outputs/sweep_bc_dagger/plan.txt
#   n=$(wc -l < outputs/sweep_bc_dagger/plan.txt)
#   sbatch --array=0-19 --cpus-per-task=$(( (n + 19) / 20 )) scripts/sweep_bc_dagger.sbatch
# Override the output directory with OUT=..., the plan with PLAN=...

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
source scripts/finished_runs.sh
OUT=${OUT:-outputs/sweep_bc_dagger}
PLAN=${PLAN:-$OUT/plan.txt}
TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASKS=${SLURM_ARRAY_TASK_COUNT:-1}
JOBS=${SLURM_CPUS_PER_TASK:-6}
PY=.venv/bin/python
export CUDA_VISIBLE_DEVICES=""   # CPU-only runs; keeps PyTorch from probing the node's GPUs
mkdir -p "$OUT"
if [[ $TASK == 0 ]]; then
  { git rev-parse HEAD; git status --short; git diff; } > "$OUT/code_version_${SLURM_ARRAY_JOB_ID:-local}.txt" 2>&1 || true
fi

mapfile -t plan < "$PLAN"
commands=()
for ((i = TASK; i < ${#plan[@]}; i += NTASKS)); do
  read -r method width labels seed out extra <<< "${plan[$i]}"
  out=${out:-$OUT}
  mkdir -p "$out"
  name="${method}_w${width}_N${labels}_seed${seed}"
  finished "$out" "$name" && continue
  run="$out/$name"
  tracks=data/tracks_w$width
  [[ $width == 8 ]] && tracks=data/tracks
  module=$([[ $method == bc ]] && echo train || echo dagger)
  commands+=("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -m racing_dagger.$module \
--tracks-dir $tracks --labels $labels --seed $seed ${EXTRA_ARGS:-} ${extra:-} --out $run > $run.log 2>&1 \
&& echo \"\$(date +%T) done $run\" || echo \"\$(date +%T) FAILED $run\"")
done

echo "$(date) task $TASK of $NTASKS on $(hostname): ${#commands[@]} runs, $JOBS at a time"
if (( ${#commands[@]} )); then
  printf '%s\0' "${commands[@]}" | xargs -0 -n 1 -P "$JOBS" bash -c
fi
echo "$(date) task $TASK finished"
