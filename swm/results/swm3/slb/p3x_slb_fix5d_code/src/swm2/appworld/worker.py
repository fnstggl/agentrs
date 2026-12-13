"""One AppWorld world in its own process (run with the AppWorld venv: ``python -m swm2.appworld.worker``).

Why a process per world (verified here): ``AppWorld.initialize`` calls ``AppWorld.close_all()`` (one live world
per process), the DB caches are module globals, and the world freezes ``time``/``datetime`` process-wide with
freezegun (``time.time()`` inside the world process returns the task's date). The runtime, the LLM client and the
cost ledger must not live under a frozen clock, and the skills validator needs two worlds at once (the run and a
pristine copy), so each world gets its own process and talks JSON lines with its parent.

Protocol: one JSON object per line on stdin; one JSON reply per line on the ORIGINAL stdout (fd 1 is re-pointed to
stderr after start-up, so nothing AppWorld prints can corrupt the channel). Ops:

* ``open {task_id, experiment}``: refuse any non-development id BEFORE ``AppWorld(...)`` is built; returns only
  what an AppWorld agent is told (instruction, supervisor name / email / phone, task date);
* ``call {app, api, args}``: exactly ONE API call, through ``AppWorld.execute`` (so the world logs it, saves its
  state and counts the interaction). The cell is ``print(json.dumps(apis.<app>.<api>(**json.loads(<literal>))))``;
  ``app`` and ``api`` must be identifiers, ``args`` a JSON object passed as a string literal (no code from the
  agent ever reaches the shell). Reply ``{ok, obs}``: the JSON response, or ``Error: <AppWorld's exception text>``;
* ``evaluate {audit_path, meta}``: runs ``AppWorld.evaluate()``; the FULL report (test names, messages) is appended
  to ``audit_path`` (outside the repository) and only ``{success, score}`` is returned;
* ``save_state`` / ``load_state {state_id}`` (harness only: branching probes), ``close``.

Guard: ``appworld.task.Task.load`` and ``appworld.ground_truth.GroundTruth.load`` are wrapped so that any
non-development id raises before a file is read, and every load is logged (``loads`` op) for the hygiene test.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")
LOADS: list[dict[str, Any]] = []


def _install_guard() -> None:
    from appworld import ground_truth as gt_mod
    from appworld import task as task_mod

    from swm2.appworld.splits import ReservedTaskError, is_dev

    def guard(kind: str, orig):
        def wrapped(cls, *a, **kw):
            tid = kw.get("task_id", a[0] if a else None)
            LOADS.append({"kind": kind, "task_id": tid, "ground_truth": kind == "GroundTruth.load" or
                          bool(kw.get("load_ground_truth", True))})
            if not is_dev(str(tid)):
                raise ReservedTaskError(f"{kind}: {tid!r} is not a development task id")
            return orig.__func__(cls, *a, **kw)
        return classmethod(wrapped)

    task_mod.Task.load = guard("Task.load", task_mod.Task.load)
    gt_mod.GroundTruth.load = guard("GroundTruth.load", gt_mod.GroundTruth.load)


def _error_text(out: str) -> str:
    """AppWorld's traceback minus the cell echo: keep the exception line(s), prefixed 'Error:'."""
    lines = out.splitlines()
    idx = [i for i, ln in enumerate(lines) if re.match(r"^\s*[A-Za-z_.]*(Exception|Error)\b.*:", ln)]
    if idx:
        txt = "\n".join(lines[idx[-1]:]).strip()
        txt = re.sub(r"^[A-Za-z_.]*(Exception|Error):\s*", "", txt)
        return "Error: " + txt
    return "Error: " + out.replace("Execution failed. Traceback:", "").strip()[-1500:]


class World:
    def __init__(self) -> None:
        self.world = None
        self.task_id = ""
        self.experiment = ""

    def open(self, task_id: str, experiment: str) -> dict[str, Any]:
        from swm2.appworld.splits import require_dev
        require_dev(task_id)                                   # before anything of the task is read
        from appworld import AppWorld
        self.world = AppWorld(task_id=task_id, experiment_name=experiment)
        self.task_id, self.experiment = task_id, experiment
        t = self.world.task
        sup = t.supervisor
        return {"instruction": t.instruction, "datetime": str(t.datetime),
                "supervisor": {k: getattr(sup, k, None) for k in ("first_name", "last_name", "email", "phone_number")},
                "output_dir": self.world.output_directory}

    def call(self, app: str, api: str, args: dict[str, Any]) -> dict[str, Any]:
        if not (isinstance(app, str) and IDENT.match(app) and isinstance(api, str) and IDENT.match(api)):
            return {"ok": False, "obs": "Error: app and api must be plain names (e.g. app='spotify', api='login')"}
        if not isinstance(args, dict):
            return {"ok": False, "obs": "Error: args must be a JSON object"}
        literal = repr(json.dumps(args))
        code = f"print(json.dumps(apis.{app}.{api}(**json.loads({literal}))))"
        out = self.world.execute(code)
        if out.startswith("Execution failed"):
            return {"ok": False, "obs": _error_text(out)}
        return {"ok": True, "obs": out.strip()}

    def evaluate(self, audit_path: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        tracker = self.world.evaluate()
        report = tracker.to_dict()
        n = int(tracker.num_tests)
        score = (tracker.pass_count / n) if n else 0.0
        Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
        with open(audit_path, "a") as f:
            f.write(json.dumps({"task_id": self.task_id, "experiment": self.experiment, "meta": meta or {},
                                "report": report}, default=str) + "\n")
        return {"success": bool(tracker.success), "score": round(score, 4)}


def main() -> None:
    proto_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)                                              # stray prints -> stderr
    sys.stdout = sys.stderr
    _install_guard()
    w = World()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            op = msg.get("op")
            if op == "open":
                res = w.open(msg["task_id"], msg["experiment"])
            elif op == "call":
                res = w.call(msg.get("app"), msg.get("api"), msg.get("args") or {})
            elif op == "evaluate":
                res = w.evaluate(msg["audit_path"], msg.get("meta"))
            elif op == "save_state":
                res = {"state_id": w.world.save_state(msg.get("state_id"))}
            elif op == "load_state":
                w.world.load_state(msg["state_id"])
                res = {}
            elif op == "loads":
                res = {"loads": LOADS}
            elif op == "close":
                if w.world is not None:
                    w.world.close()
                proto_out.write(json.dumps({"ok": True}) + "\n")
                break
            else:
                raise ValueError(f"unknown op {op!r}")
            reply = {"ok": True, **res} if op != "call" else res
        except Exception as e:  # noqa: BLE001 -- reported to the parent, the process stays up
            reply = {"ok": False, "fatal": True, "error": f"{type(e).__name__}: {e}",
                     "trace": traceback.format_exc()[-2000:]}
        proto_out.write(json.dumps(reply, default=str) + "\n")
    proto_out.flush()


if __name__ == "__main__":
    t0 = time.time()
    main()
