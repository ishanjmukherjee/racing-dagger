"""Record sweeps' run directories in git without adding them to ``main``.

For each sweep directory:

* commits its run directories, and nothing else, to the branch ``runs/<sweep>``,
* rewrites its ``reports.jsonl.gz`` and its entry in ``outputs/runs.json``, to be
  committed with the analysis as usual.

Then push the branch, as printed. ``git clone --depth 1`` downloads only the
default branch, so these branches don't slow it down. Keep them: the commits in
``outputs/runs.json`` are fetched from there. A sweep recorded before must have
all its runs on disk (``scripts/fetch_runs.py``), so that the new commit is
complete.

Usage, from the repository root: uv run python scripts/archive_runs.py SWEEP_DIR...
"""

import argparse
import json
from pathlib import Path

from racing_dagger import runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweeps", type=Path, nargs="+", metavar="SWEEP_DIR")
    args = parser.parse_args()

    manifest = json.loads(runs.MANIFEST.read_text()) if runs.MANIFEST.exists() else {}
    branches = []
    for sweep in args.sweeps:
        if sweep.is_absolute() or sweep.parent != runs.MANIFEST.parent:
            parser.error(f"{sweep}: expected a path like outputs/sweep_x, from the repository root")
        runs.require_runs(sweep)
        reports = runs.load_reports(sweep)
        if not reports:
            parser.error(f"{sweep} has no run directories")
        branch, commit = runs.commit_runs(sweep, reports)
        runs.write_reports(sweep, reports)
        manifest[sweep.name] = {"commit": commit, "n_runs": len(reports)}
        branches.append(branch)
        print(f"{sweep}: {len(reports)} runs in {commit[:9]} on {branch}")
    runs.MANIFEST.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n")
    print(f"updated {runs.MANIFEST}; now run: git push origin {' '.join(branches)}")


if __name__ == "__main__":
    main()
