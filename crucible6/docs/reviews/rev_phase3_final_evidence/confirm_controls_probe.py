"""WS-REV2 (REV_PHASE3_FINAL): the confirmation path when the plan holds a CONTROL arm (random / frozen VERIFIED at g0,
draft 1.3 last bullet and the O8 trip-wire). Smoke context only; protocol.SEALED_ROOT is replaced by a temporary
stand-in BEFORE any guard is imported or called, so nothing resolves, stats or opens the real sealed root.

It writes a confirmation plan with one learning arm (ppo, a first VERIFIED claim at 1e3) and one control (random,
VERIFIED at g0), fakes the ppo confirmation runs' state as completed, and calls `phase3_driver.cmd_sums --role
confirm` (draft 6.7 step 9: the manifest committed before `mint --role confirm`).

usage: python confirm_controls_probe.py <scratch dir>"""
import json
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

C6 = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(C6 / "src"))
sys.path.insert(0, str(C6 / "experiments" / "discovery" / "phase3"))

import protocol as PR  # noqa: E402

scratch = Path(sys.argv[1])
scratch.mkdir(parents=True, exist_ok=True)
standin = Path(tempfile.mkdtemp(prefix="real-root-standin-", dir=scratch))
PR.SEALED_ROOT = str(standin)                     # before guards / driver are imported

import phase3_driver as D  # noqa: E402

root = Path(tempfile.mkdtemp(prefix="p3-smoke-", dir=scratch))
ctx = D.Ctx(smoke=True, root=root, sealed_root=root / "sealed-standin")
plan = {"schema": "crucible6/phase3-confirm-plan/v1", "experiment_id": ctx.experiment_id, "forced": True,
        "seeds": list(PR.SMOKE_CONFIRM_SEEDS),
        "arms": {"ppo": {"types": {"intake": 1000}, "checkpoints": [1000], "budget": 1000, "training": True},
                 "random": {"types": {"intake": 0}, "checkpoints": [0], "budget": 0, "training": False}}}
(ctx.paths()["plans"]).mkdir(parents=True, exist_ok=True)
(ctx.paths()["plans"] / "confirm-plan.json").write_text(json.dumps(plan))
for s in PR.SMOKE_CONFIRM_SEEDS:
    d = ctx.paths()["runs"] / PR.run_id("ppo", s, "confirm")
    d.mkdir(parents=True)
    rr = d / "run_record.jsonl"
    rr.write_text("{}\n")
    (d / "state.json").write_text(json.dumps({"status": "completed", "checkpoints": [],
                                              "initial_checkpoint_sha256": "0" * 64, "run_record": str(rr),
                                              "agent_environment_transitions": 1000}))
out = {"plan_arms": sorted(plan["arms"])}
try:
    m = D.cmd_sums(ctx, SimpleNamespace(role="confirm", out=str(root / "conf-manifest.json")))
    out["result"] = "manifest written"
    out["manifest_runs"] = sorted(m["runs"])
except Exception as e:                            # noqa: BLE001
    out["result"] = f"{type(e).__name__}: {e}"
    out["traceback_tail"] = traceback.format_exc().strip().splitlines()[-3:]
print(json.dumps(out, indent=1))
