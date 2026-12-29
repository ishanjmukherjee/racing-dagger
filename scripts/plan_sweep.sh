#!/bin/bash
# Write the list of sweep runs that still lack a report, one per line:
#   method width labels seed [LINE_SUFFIX]
# The grid comes from METHODS, WIDTHS, BUDGETS and SEEDS (space-separated);
# runs that already have a report under OUT, in their own directory or in its
# reports.jsonl.gz, are left out, so the plan covers only new work. sweep_bc_dagger.sbatch reads this file.
#
# LINE_SUFFIX, if set, is appended to every line: an output directory
# followed by extra arguments for those runs. Plans for several settings can
# then be concatenated into one, for example
#   OUT=outputs/noise0.2 LINE_SUFFIX="outputs/noise0.2 --noise 0.2" scripts/plan_sweep.sh
#
# Usage, from the repository root:
#   WIDTHS="8 3 2.5 2" BUDGETS="1000 2000 3000 10000 30000 100000" \
#     scripts/plan_sweep.sh > outputs/sweep_bc_dagger/plan.txt

set -euo pipefail
source "$(dirname "$0")/finished_runs.sh"
OUT=${OUT:-outputs/sweep_bc_dagger}
METHODS=${METHODS:-"dagger bc"}
WIDTHS=${WIDTHS:-"8 3 2"}
BUDGETS=${BUDGETS:-"100000 30000 10000 3000"}
SEEDS=${SEEDS:-"0 1 2 3 4"}

# DAgger first so array tasks, which take every N-th line, share it evenly.
for method in $METHODS; do
  for labels in $BUDGETS; do
    for width in $WIDTHS; do
      for seed in $SEEDS; do
        finished "$OUT" "${method}_w${width}_N${labels}_seed${seed}" && continue
        echo "$method $width $labels $seed${LINE_SUFFIX:+ $LINE_SUFFIX}"
      done
    done
  done
done
