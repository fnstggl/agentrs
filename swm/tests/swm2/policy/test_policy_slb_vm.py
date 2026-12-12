"""Policy learning on a tiny REAL ServeLearnBench slice with fake models (VM venv only; skipped elsewhere).

  SWM_VM_VENV=/home/<vm user>/swm/slb-venv scripts/vm/run.sh -e SWM_VM_VENV -- python -m pytest tests/swm2/policy -q

Never prints task or policy text: operations, field names and counts only."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("servelearnbench")
TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "experiments" / "swm3" / "slb"))
SLICE = ["--scenario", "banking_l1", "--windows", "0", "--serving-per-window", "14", "--test-per-window", "4",
         "--fake", "--no-skills"]
ARMS = ["--arms", "R2", "R2P=R2+policy_learning=true"]


def test_policy_arm_on_a_real_slice_learns_rows_and_serves_them_frozen(tmp_path):
    import run as R
    out, work = tmp_path / "out", tmp_path / "work"
    base = [*SLICE, *ARMS, "--out", str(out), "--work", str(work), "--run-id", "p3x_slb_policy_faketest"]
    for arm in ("R2", "R2P"):
        assert R.main(["learn", "--arm", arm, *base]) == 0
    assert R.main(["test", *base]) == 0
    pol = work / "systems" / "R2P_r1" / "policy"
    rows = [json.loads(x) for x in (pol / "rows.jsonl").read_text().splitlines()]
    serving = [json.loads(x) for x in (out / "serving_R2P_r1.jsonl").read_text().splitlines()]
    assert len(serving) == 14 and 10 <= len(rows) <= 14          # every served episode with a decision is a row
    assert all(r["decision"] and r["feats"] and r["anchor"] for r in rows)
    assert {r["full"] for r in rows} <= {True, False} and all(r["score"] == s["score"] for r, s in zip(rows, serving)) \
        or len(rows) < 14
    tables = json.loads((pol / "tables.json").read_text())
    kinds = next(iter(tables.values()))
    print("\nkinds:", {k: (t["n"], len(t["rules"]), len(t["avoid"])) for k, t in kinds.items()})
    assert kinds and all(k.split("|")[0] == rows[0]["anchor"] for k in kinds)
    assert not (work / "systems" / "R2_r1" / "policy").exists()   # the flag is the only difference
    # the frozen snapshot carries the policy; a test episode reads it and adds nothing to it
    snap = work / "snaps" / "R2P_r1" / "w0" / "policy"
    assert (snap / "rows.jsonl").read_text() == (pol / "rows.jsonl").read_text()
    tr = [json.load(gzip.open(p)) for p in sorted((out / "traces" / "R2P").glob("*.json.gz"))]
    assert len(tr) == 4 and all("policy" in t["trace"] and t["trace"]["policy"]["learn"] is False for t in tr)
    assert all("learned" not in t["trace"]["policy"] for t in tr)
    tr2 = [json.load(gzip.open(p)) for p in sorted((out / "traces" / "R2").glob("*.json.gz"))]
    assert all("policy" not in t["trace"] for t in tr2)
