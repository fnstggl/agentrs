"""Observatory service (scripts/observatory_service.py): write confinement, minimal child environment, and one real
regeneration cycle from fixture run records (tests/obs_fixtures.py; nothing here is evidence)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("observatory_service", SCRIPTS / "observatory_service.py")
svc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(svc)

from obs_fixtures import write_fixture_run  # noqa: E402


def test_confinement_refuses_overlap(tmp_path):
    obs, exp = tmp_path / "obs", tmp_path / "exp"
    svc.check_confinement([obs / "reports", obs / "state"], [exp])               # disjoint: fine
    with pytest.raises(SystemExit):
        svc.check_confinement([exp / "r1" / "reports"], [exp])                    # writing into a run tree
    with pytest.raises(SystemExit):
        svc.check_confinement([obs / "reports"], [tmp_path])                      # reading its own output
    rc = svc.main(["--root", str(exp / "reports"), "--state-dir", str(obs / "state"), "--no-auth", "--no-watch",
                   "--telemetry-root", str(exp), "--port", "0"])
    assert rc == 2


def test_token_file_must_live_in_state_dir(tmp_path):
    rc = svc.main(["--root", str(tmp_path / "obs" / "reports"), "--state-dir", str(tmp_path / "obs" / "state"),
                   "--token-file", str(tmp_path / "obs" / "reports" / "token"), "--create-token", "--no-watch",
                   "--port", "0"])
    assert rc == 2 and not (tmp_path / "obs" / "reports" / "token").exists()


def test_child_env_is_minimal(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_INSTANCE_VARIABLE", "x")
    a = argparse.Namespace(state_dir=str(tmp_path / "state"))
    env = svc.child_env(a)
    assert "SOME_INSTANCE_VARIABLE" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["OMP_NUM_THREADS"] == "1"
    assert env["MPLCONFIGDIR"].startswith(str((tmp_path / "state").resolve()))


def test_one_regeneration_cycle(tmp_path):
    exp = tmp_path / "exp"
    write_fixture_run(exp / "fx-a" / "run_record.jsonl", run_id="fx-a", seed=0)
    write_fixture_run(exp / "fx-b" / "run_record.jsonl", run_id="fx-b", seed=1, end=False)
    obs = tmp_path / "obs"
    a = argparse.Namespace(root=str(obs / "reports"), state_dir=str(obs / "state"), telemetry_root=[str(exp)],
                           registry_root=[str(exp)], replays=[], snapshot_path=str(obs / "snapshot" / "latest.html"),
                           snapshot_max_bytes=9.5e6, report_timeout=600, version_interval=3600,
                           versions_max_bytes=600e6)
    (obs / "state").mkdir(parents=True)
    before = {p: p.read_bytes() for p in exp.rglob("*") if p.is_file()}
    st = svc.State(obs / "state" / "service.json", {"service": "test"})
    assert svc.generate(a, st)
    d = json.loads((obs / "state" / "service.json").read_text())
    assert d["generations_ok"] == 1 and d["last_generation"]["result"]["runs"] == 2
    assert d["last_generation"]["result"]["verified_discoveries"] == 0
    m = json.loads((obs / "reports" / "latest" / "metrics.json").read_text())
    assert m["headline"]["in_progress"] == 1 and m["headline"]["verified_discoveries"] == 0
    snap = obs / "snapshot" / "latest.html"
    assert snap.is_file() and snap.stat().st_size < 9.5e6
    assert "<script src=" not in snap.read_text()
    assert before == {p: p.read_bytes() for p in exp.rglob("*") if p.is_file()}   # inputs untouched
    assert sorted(p.name for p in exp.rglob("*") if p.is_file()) == ["run_record.jsonl", "run_record.jsonl"]
