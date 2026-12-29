# Sourced by plan_sweep.sh and sweep_bc_dagger.sbatch.
#
# finished SWEEP_DIR RUN_NAME succeeds if the run has a report, either in its
# own directory or in the sweep's reports.jsonl.gz, which git tracks in place
# of the run directories.

declare -A _reports_read _archived
finished() {
  [[ -f "$1/$2/report.json" ]] && return 0
  if [[ -z ${_reports_read[$1]:-} ]]; then
    _reports_read[$1]=1
    local name
    if [[ -f "$1/reports.jsonl.gz" ]]; then
      while read -r name; do
        _archived[$1/$name]=1
      done < <(gzip -dc "$1/reports.jsonl.gz" | sed -nE 's/^\{"run":"([^"]+)".*/\1/p')
    fi
  fi
  [[ -n ${_archived[$1/$2]:-} ]]
}
