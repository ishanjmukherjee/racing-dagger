"""Restore sweeps' run directories (reports, checkpoints, per-car results) from git.

Copies each sweep's run directories from the commit named in
``outputs/runs.json``. Only the requested files are downloaded, and files already on
disk are kept. Loss curves (``curve.png``) make up most of the older sweeps' size
and no script reads them, so they are left out unless ``--curves`` is given.
A sweep whose run directories are all there is skipped.

Usage, from the repository root:
  uv run python scripts/fetch_runs.py SWEEP_DIR... | --all  [--curves]
"""

import argparse
import json
import subprocess
from pathlib import Path

from racing_dagger import runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweeps", type=Path, nargs="*", metavar="SWEEP_DIR")
    parser.add_argument("--all", action="store_true", help="every sweep in outputs/runs.json")
    parser.add_argument("--curves", action="store_true", help="also fetch loss curves (curve.png)")
    parser.add_argument("--url", help="repository to fetch from (default: this checkout's origin)")
    args = parser.parse_args()

    manifest = json.loads(runs.MANIFEST.read_text())
    sweeps = [runs.MANIFEST.parent / name for name in manifest] if args.all else args.sweeps
    if not sweeps:
        parser.error("name at least one sweep directory, or pass --all")
    if unknown := [str(s) for s in sweeps if s.name not in manifest]:
        parser.error(f"not in {runs.MANIFEST}: {', '.join(unknown)}")
    url = args.url or subprocess.check_output(["git", "remote", "get-url", "origin"], text=True).strip()

    for sweep in sweeps:
        directories = f"/outputs/{sweep.name}/*_seed*/"
        try:
            runs.require_runs(sweep)
            if not args.curves:
                print(f"{sweep}: run directories already on disk")
                continue
            patterns = [f"{directories}curve.png"]
        except FileNotFoundError:
            patterns = [directories] if args.curves else [directories, "!curve.png"]
        written, kept = runs.fetch_files(url, manifest[sweep.name]["commit"], patterns, Path("."))
        print(f"{sweep}: wrote {written} files" + (f", kept {kept} already there" if kept else ""), flush=True)


if __name__ == "__main__":
    main()
