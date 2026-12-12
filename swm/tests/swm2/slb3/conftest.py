"""SWM3 presets on ServeLearnBench (step-level adapter ``swm2.envs.slb``, runner ``experiments/swm3/slb/run.py``).

Fake models only: no network, no paid call. Needs ``servelearnbench`` (VM venv ``~/swm/slb-venv``):

  SWM_VM_VENV=/home/<vm user>/swm/slb-venv scripts/vm/run.sh -e SWM_VM_VENV -- python -m pytest tests/swm2/slb3 -q -s

Only the DEVELOPMENT scenario banking_l1 is built. Tests never print task text: what they show (``-s``) are
operation names, slot names and counts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slb3_helpers import SLICE, TRACK, Recorder  # noqa: E402,F401  (also puts src/ and the runner on sys.path)


@pytest.fixture(scope="session")
def run_mod() -> Any:
    import run as R  # experiments/swm3/slb/run.py
    return R


@pytest.fixture(scope="session")
def dev(run_mod: Any) -> Any:
    from swm2.envs.slb import SLBDev
    return SLBDev("banking_l1")


@pytest.fixture(scope="session")
def slb_run(run_mod: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """plan -> learn R1, R2 -> frozen test R0, R1, R2 (2 shards) -> analyze, on a tiny slice of banking_l1."""
    base = tmp_path_factory.mktemp("slb3")
    args = SLICE + ["--work", str(base / "work"), "--out", str(base / "out")]
    rc = {"plan": run_mod.main(["plan"] + args)}
    for arm in ("R0", "R1", "R2"):
        rc[f"learn_{arm}"] = run_mod.main(["learn", "--arm", arm] + args)
    digests = {p.name: json.loads(p.read_text())["digest"] for p in (base / "work" / "snaps").glob("*/w*.json")}
    before = {str(p): run_mod.tree_digest(p) for p in (base / "work" / "snaps").glob("*/w[0-9]")}
    sys_before = {a: run_mod.tree_digest(base / "work" / "systems" / f"{a}_r1") for a in ("R1", "R2")}
    for shard in (0, 1):
        rc[f"test_{shard}"] = run_mod.main(["test", "--shard", str(shard), "--nshards", "2"] + args)
    sys_after = {a: run_mod.tree_digest(base / "work" / "systems" / f"{a}_r1") for a in ("R1", "R2")}
    rc["analyze"] = run_mod.main(["analyze"] + args)
    return {"base": base, "args": args, "rc": rc, "snap_digests_before": before, "meta_digests": digests,
            "sys_before": sys_before, "sys_after_test": sys_after}
