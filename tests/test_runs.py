import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from racing_dagger import runs
from racing_dagger.train import save_history

SCRIPTS = Path(__file__).parent.parent / "scripts"


def make_sweep(root, names=("bc_w2_N1000_seed0", "bc_w2_N1000_seed1", "dagger_w2_N1000_seed0")):
    sweep = root / "sweep_x"
    for i, name in enumerate(names):
        (sweep / name).mkdir(parents=True)
        (sweep / name / "report.json").write_text(json.dumps({"eval": {"crash_free": i / 7}}, indent=2) + "\n")
        (sweep / name / "policy.pt").write_bytes(bytes([i]) * 100)
    return sweep


def remove_runs(sweep):
    for path in sweep.glob("*_seed*/*"):
        path.unlink()
    for path in sweep.glob("*_seed*"):
        path.rmdir()


def test_reports_survive_without_run_directories(tmp_path):
    sweep = make_sweep(tmp_path)
    before = runs.load_reports(sweep)
    assert list(before) == sorted(before) and len(before) == 3
    runs.write_reports(sweep, before)
    first = (sweep / runs.REPORTS).read_bytes()
    remove_runs(sweep)
    assert runs.load_reports(sweep) == before
    runs.write_reports(sweep, before)
    assert (sweep / runs.REPORTS).read_bytes() == first


def test_run_directory_overrides_and_extends_reports_file(tmp_path):
    sweep = make_sweep(tmp_path)
    runs.write_reports(sweep, runs.load_reports(sweep))
    (sweep / "bc_w2_N1000_seed0" / "report.json").write_text('{"new": 1}')
    (sweep / "bc_w2_N1000_seed9").mkdir()
    (sweep / "bc_w2_N1000_seed9" / "report.json").write_text('{"new": 2}')
    reports = runs.load_reports(sweep)
    assert reports["bc_w2_N1000_seed0"] == {"new": 1} and reports["bc_w2_N1000_seed9"] == {"new": 2}
    assert len(reports) == 4


def test_run_files_refuses_a_partly_fetched_sweep(tmp_path):
    sweep = make_sweep(tmp_path)
    runs.write_reports(sweep, runs.load_reports(sweep))
    assert len(runs.run_files(sweep, "policy.pt")) == 3
    (sweep / "bc_w2_N1000_seed1" / "report.json").unlink()
    with pytest.raises(FileNotFoundError, match="1 of 3 .*fetch_runs.py"):
        runs.run_files(sweep, "policy.pt")


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def test_archive_and_fetch_round_trip(tmp_path):
    origin, repo = tmp_path / "origin", tmp_path / "repo"
    git(tmp_path, "init", "-q", "--bare", origin)
    git(origin, "config", "uploadpack.allowFilter", "true")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(tmp_path, "init", "-q", "-b", "main", repo)
    git(repo, "config", "user.name", "t")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "remote", "add", "origin", origin.as_uri())
    (repo / ".gitignore").write_text("outputs/sweep_*/*_seed*/\n")
    sweep = make_sweep(repo / "outputs")
    (sweep / "bc_w2_N1000_seed0" / "curve.png").write_bytes(b"png")
    contents = {p: p.read_bytes() for p in sweep.glob("*_seed*/*")}

    def script(name, *args):
        return subprocess.run([sys.executable, SCRIPTS / name, *args], cwd=repo, capture_output=True, text=True)

    assert script("archive_runs.py", "outputs/sweep_x").returncode == 0
    git(repo, "push", "-q", "origin", "runs/sweep_x")
    first = git(repo, "rev-parse", "runs/sweep_x")
    # Nothing but the reports file and manifest shows up for the main branch.
    git(repo, "add", ".")
    assert git(repo, "ls-files").split() == [".gitignore", "outputs/runs.json", "outputs/sweep_x/reports.jsonl.gz"]

    remove_runs(sweep)
    assert "wrote 6 files" in script("fetch_runs.py", "outputs/sweep_x").stdout
    curve = sweep / "bc_w2_N1000_seed0" / "curve.png"
    assert not curve.exists()
    assert "already on disk" in script("fetch_runs.py", "--all").stdout
    assert "wrote 1 files" in script("fetch_runs.py", "--all", "--curves").stdout
    assert {p: p.read_bytes() for p in sweep.glob("*_seed*/*")} == contents

    # A rerun after losing one report restores it and keeps local changes.
    (sweep / "bc_w2_N1000_seed0" / "policy.pt").write_bytes(b"local")
    (sweep / "bc_w2_N1000_seed1" / "report.json").unlink()
    assert script("archive_runs.py", "outputs/sweep_x").returncode != 0
    assert "wrote 1 files, kept 5" in script("fetch_runs.py", "outputs/sweep_x").stdout
    assert (sweep / "bc_w2_N1000_seed0" / "policy.pt").read_bytes() == b"local"

    # Archiving again keeps the first commit reachable.
    assert script("archive_runs.py", "outputs/sweep_x").returncode == 0
    assert git(repo, "rev-parse", "runs/sweep_x^") == first


def test_plan_leaves_out_runs_known_only_from_the_reports_file(tmp_path):
    sweep = make_sweep(tmp_path)
    runs.write_reports(sweep, runs.load_reports(sweep))
    remove_runs(sweep)
    env = {"PATH": "/usr/bin:/bin", "OUT": str(sweep), "WIDTHS": "2", "BUDGETS": "1000", "SEEDS": "0 1"}
    plan = subprocess.run(["bash", SCRIPTS / "plan_sweep.sh"], env=env, capture_output=True, text=True, check=True)
    assert plan.stdout == "dagger 2 1000 1\n"


def test_history_saved_as_columns(tmp_path):
    history = [{"step": 0, "val_mse": 0.5}, {"step": 250, "val_mse": 0.25, "drive_score": 3.0}]
    save_history(history, tmp_path / "history.npz")
    saved = np.load(tmp_path / "history.npz")
    assert saved["step"].tolist() == [0, 250] and saved["val_mse"].tolist() == [0.5, 0.25]
    assert np.isnan(saved["drive_score"][0]) and saved["drive_score"][1] == 3.0
