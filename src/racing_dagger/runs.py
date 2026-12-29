"""Sweep results: reports in every checkout, per-run files fetched when needed.

A sweep directory ``outputs/sweep_*`` holds one directory per training run
(``*_seed<n>``), with its report, checkpoint and per-car results. Git ignores
those directories on ``main``, which tracks two things in their place:

* ``<sweep>/reports.jsonl.gz``: every run's ``report.json``, one per line,
* ``outputs/runs.json``: for each sweep, the commit that holds its run directories.

``scripts/fetch_runs.py`` restores run directories from those commits and
``scripts/archive_runs.py`` records new ones. Reports are available without
fetching anything; checkpoints and ``.npz`` files are not.
"""

import gzip
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

REPORTS = "reports.jsonl.gz"
MANIFEST = Path("outputs/runs.json")
RUN_GLOB = "*_seed*/report.json"


def archived_reports(sweep: Path) -> dict[str, dict]:
    """Run name -> report, from the sweep's tracked reports file (empty if it has none)."""
    path = Path(sweep) / REPORTS
    if not path.exists():
        return {}
    with gzip.open(path, "rt") as f:
        return {row["run"]: row["report"] for row in map(json.loads, f)}


def load_reports(sweep: Path) -> dict[str, dict]:
    """Run name -> report for every run of a sweep, sorted by name.

    Combines the tracked reports file with run directories on disk; a run
    directory's own ``report.json`` wins.
    """
    reports = archived_reports(sweep)
    reports |= {p.parent.name: json.loads(p.read_text()) for p in Path(sweep).glob(RUN_GLOB)}
    return dict(sorted(reports.items()))


def write_reports(sweep: Path, reports: dict[str, dict]) -> None:
    """Write the sweep's reports file. Equal reports give identical bytes."""
    rows = (json.dumps({"run": name, "report": r}, separators=(",", ":")) for name, r in sorted(reports.items()))
    path = Path(sweep) / REPORTS
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gzip.compress(("\n".join(rows) + "\n").encode(), mtime=0))
    os.replace(tmp, path)


def require_runs(sweep: Path) -> None:
    """Raise unless every run in the sweep's reports file has its directory on disk.

    Without this, a script that globs for checkpoints or ``.npz`` files would
    quietly plot whichever runs happen to be there.
    """
    sweep = Path(sweep)
    names = archived_reports(sweep)
    missing = sum(not (sweep / name / "report.json").exists() for name in names)
    if missing:
        raise FileNotFoundError(
            f"{missing} of {len(names)} run directories of {sweep} are not on disk; "
            f"fetch them with: uv run python scripts/fetch_runs.py {sweep}"
        )


def run_files(sweep: Path, name: str) -> list[Path]:
    """Every run's file called ``name``, sorted, once the sweep's runs are known to be on disk."""
    require_runs(sweep)
    return sorted(Path(sweep).glob(f"*_seed*/{name}"))


def _git(*args: str | Path, cwd: Path | None = None, env: dict | None = None, stdin: str | None = None) -> str:
    result = subprocess.run(["git", *map(str, args)], cwd=cwd, env=env, input=stdin, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"git {' '.join(map(str, args))} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def commit_runs(sweep: Path, names: Iterable[str]) -> tuple[str, str]:
    """Commit a sweep's run directories, and nothing else, to the branch ``runs/<sweep>``.

    The checked-out branch, index and working tree are left alone. If the
    branch exists the new commit goes on top of it, so commits recorded earlier
    stay reachable. Returns the branch and the commit.
    """
    branch = f"runs/{Path(sweep).name}"
    files = [p.as_posix() for name in names for p in sorted((Path(sweep) / name).rglob("*"))
             if p.is_file() and not p.name.endswith((".log", ".tmp.npz", ".part"))]
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ | {"GIT_INDEX_FILE": f"{tmp}/index"}
        _git("update-index", "--add", "--stdin", env=env, stdin="\n".join(files) + "\n")
        tree = _git("write-tree", env=env)
    old = _git("for-each-ref", "--format=%(objectname)", f"refs/heads/{branch}")
    commit = _git("commit-tree", tree, *(["-p", old] if old else []), "-m", f"Run directories of {Path(sweep).name}")
    _git("update-ref", f"refs/heads/{branch}", commit)
    return branch, commit


def fetch_files(url: str, commit: str, patterns: list[str], root: Path) -> tuple[int, int]:
    """Copy the files of a remote commit that match sparse-checkout patterns into ``root``.

    Works in a temporary repository and downloads only the matching files, so
    the caller's repository does not grow. A file that already exists is kept
    as it is, and each file gets its final name only once complete, so an
    interrupted fetch can be rerun. Returns the numbers of files written and kept.
    """
    written = kept = 0
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        _git("init", "-q", cwd=repo)
        _git("config", "gc.auto", "0", cwd=repo)
        _git("remote", "add", "origin", url, cwd=repo)
        _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit, cwd=repo)
        # A sparse checkout of the whole commit downloads its files in one
        # batch; checking out paths would send a request per file.
        _git("sparse-checkout", "set", "--no-cone", *patterns, cwd=repo)
        _git("checkout", "-q", "--detach", commit, cwd=repo)
        for source in sorted(repo.glob("outputs/**/*")):
            if not source.is_file():
                continue
            target = Path(root) / source.relative_to(repo)
            if target.exists():
                kept += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            shutil.copyfile(source, part)
            os.replace(part, target)
            written += 1
    return written, kept
