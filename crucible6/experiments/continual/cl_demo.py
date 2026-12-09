#!/usr/bin/env python
"""WS-CL engineering demo (docs/CONTINUAL_PROTOCOL.md section 13). ENGINEERING EVIDENCE ONLY: it shows that the
continual pipeline runs on real harness runs and that the Observatory's G03 / G04 / G06 / G07 fill from the
resulting records. It is not evidence about any learner.

    python experiments/continual/cl_demo.py plan
    python experiments/continual/cl_demo.py run [--replicates 0 1] [--seeds 0 1] [--conditions continual fresh ...]
    python experiments/continual/cl_demo.py confirm            # CRIT-D3 at every phase-final checkpoint (continual)
    python experiments/continual/cl_demo.py analyse            # records, summaries, retention matrix
    python experiments/continual/cl_demo.py report             # Observatory report of the demo root only
    python experiments/continual/cl_demo.py all                # run, confirm, analyse, report (resumable)

Lane 28-29,84-85 (taskset by the caller), JAX_PLATFORMS=cpu, CUDA_VISIBLE_DEVICES="". Every unit is resumable:
re-running the same command skips completed units and phases and restarts an interrupted phase from its start.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

C6 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(C6 / "src"))

EXPERIMENT = "c6-cl-demo-1"
ROOT = Path("/workspace/crucible6-runs/cl/demo-1")
CAPS = ("A-intake", "A-ignition", "A-mixing")
DEMO = dict(budget=100_000, n_train_worlds=64, n_acq_worlds=32, n_ret_worlds=16, episodes=4, n_world_slots=32,
            signal="intake", chunk=1)
CONDITIONS = ("continual", "fresh", "weight_only")
WALL_PER_UNIT_S = 7200


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def specs(n_replicates: int = 2):
    from crucible6.continual import spec as SP
    return SP.make_streams(EXPERIMENT, CAPS, n_replicates=n_replicates, **DEMO)


def status(root: Path) -> dict:
    out = {}
    for f in sorted(root.glob(f"{EXPERIMENT}-r*/*/state.json")):
        st = json.loads(f.read_text())
        out[f"{st['stream_id']}/{st['condition']}-s{st['seed']}"] = {
            "status": st["status"], "phases": {k: v.get("status") for k, v in st["phases"].items()},
            "attempts": st.get("attempts")}
    return out


def write_status(root: Path, extra: dict | None = None) -> None:
    from crucible6.continual.capability import atomic_write
    d = {"experiment_id": EXPERIMENT, "label": "ENGINEERING EVIDENCE ONLY (development)", "root": str(root),
         "units": status(root), "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "resume_command": "cd /workspace/agentrs-wt-c6-cl/crucible6 && nohup setsid env CUDA_VISIBLE_DEVICES= "
                           "JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 PYTHONPATH=src taskset -c 28-29,84-85 timeout 14400 "
                           "/workspace/venvs/crucible/bin/python experiments/continual/cl_demo.py all >> "
                           f"{root}/logs/demo.log 2>&1 < /dev/null &", **(extra or {})}
    atomic_write(root / "status.json", json.dumps(d, indent=1, sort_keys=True).encode(), mode=0o644)


def cmd_plan(a):
    from crucible6.continual import spec as SP
    ss = specs(len(a.replicates) if a.replicates else 2)
    print(json.dumps({"experiment": EXPERIMENT, "williams_orders": SP.williams_orders(list(CAPS)),
                      "streams": [dict(s.to_dict(), sha256=s.sha256()) for s in ss],
                      "capabilities": [SP.capability(c).describe() for c in CAPS]}, indent=1, default=str))


def cmd_run(a):
    from crucible6.continual.runner import StreamRunner
    root = Path(a.root)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    ss = specs(max(a.replicates) + 1)
    for r in a.replicates:
        for seed in a.seeds:
            for cond in a.conditions:
                t0 = time.time()
                st = StreamRunner(ss[r], cond, seed, "ppo", root, wall_limit_s=WALL_PER_UNIT_S, log=log,
                                  argv=sys.argv).run()
                log(f"unit {ss[r].stream_id}/{cond}-s{seed}: {st['status']} ({time.time() - t0:.0f} s)")
                write_status(root)


def cmd_confirm(a):
    from crucible6.continual.confirm import confirm
    out = confirm(a.root, EXPERIMENT, condition="continual", learner="ppo", which="phase_final", log=log)
    log(json.dumps([{k: r.get(k) for k in ("stream_id", "phase", "capability", "verdict", "failed_checks")}
                    for r in out]))


def cmd_analyse(a):
    from crucible6.continual.analysis import analyse
    s = analyse(a.root, EXPERIMENT)
    log(json.dumps({k: s[k] for k in ("n_units", "tau", "r0", "retention_state_counts", "change_class_counts",
                                      "determinism_phase1")}, default=str))
    for t in s["transfer"]["capability"]:
        log(t["capability"], t["condition"], "estimable" if t["estimable"] else "NOT ESTIMABLE", t.get("estimate"),
            t["bootstrap"]["estimate"].get("ci95"), t.get("reason") or "")
    write_status(Path(a.root), {"analysis": str(Path(a.root) / "analysis" / EXPERIMENT)})


def cmd_report(a):
    out = Path(a.root) / "observatory"
    cmd = [sys.executable, str(C6 / "scripts" / "observatory_report.py"), "--out", str(out), "--telemetry-root",
           str(a.root), "--no-historical", "--no-plotly"]
    log(" ".join(cmd))
    subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONPATH=str(C6 / "src")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "run", "confirm", "analyse", "report", "all"])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--replicates", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd in ("run", "all"):
        cmd_run(a)
    if a.cmd in ("confirm", "all"):
        cmd_confirm(a)
    if a.cmd in ("analyse", "all"):
        cmd_analyse(a)
    if a.cmd in ("report", "all"):
        cmd_report(a)


if __name__ == "__main__":
    main()
