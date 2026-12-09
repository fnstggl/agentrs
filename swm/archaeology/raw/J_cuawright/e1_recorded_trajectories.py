"""Team J offline experiment E1: the LLM-free half of `learn` on CUAWright's three recorded
Google-Flights trajectories, plus the shipped executable skill's CLI surface.
"""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cuawright.webwright.skill_factory as SF
import cuawright.webwright.skill_factory.learn as L
from cuawright.webwright.skill_factory.gate import gate
from cuawright.webwright.skill_factory.update import Trace, _memorized_answer

EX = Path(SF.__file__).parent / "examples"
OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


runs = L.collect_runs(EX / "trajectories", {"runs": {}})
log("collect_runs ->", len(runs), "runs")
for r in runs:
    g = gate(r["answer"], method="self_verify", status=r["status"])
    code = (Path(r["dir"]) / "final_script.py").read_text()
    t = Trace("T", code, answer=r["answer"])
    log(f"  {r['task_id']}: answer={r['answer']} gate={g.admit} ({g.reason}) memorised={_memorized_answer(t)} "
        f"script_lines={len(code.splitlines())}")
    log(f"    stripped task: {r['task'][:150]}")
log("canonicalize_answers fast path (no LLM):",
    L.canonicalize_answers("T", [r["answer"] for r in runs])[0])

# learn --dry-run with the grouping LLM stubbed: shows the plan, writes nothing
L.llm_json = lambda s, u, **k: {"groups": [{"template": "What is the earliest nonstop flight from {{origin_city}} ({{origin_code}}) to {{destination_city}} ({{destination_code}}) on {{date}} (one-way)? ...",
                                            "members": [{"i": i, "params": {}} for i in range(len(runs))]}]}
with tempfile.TemporaryDirectory() as td:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        L.learn(str(EX / "trajectories"), str(Path(td) / "lib"), dry_run=True)
    log("learn --dry-run (stubbed grouping):")
    for line in buf.getvalue().splitlines():
        log("   |", line)

# the shipped executable skill: CLI shim help (no browser) and an attempted run
skill = next((EX / "learned_library").glob("*/skill.py"))
p = subprocess.run([sys.executable, str(skill), "--help"], capture_output=True, text=True, timeout=60)
log("skill.py --help rc=", p.returncode)
for line in p.stdout.splitlines()[:12]:
    log("   |", line)
with tempfile.TemporaryDirectory() as td:
    p = subprocess.run([sys.executable, str(skill), "--origin-city", "Seattle", "--origin-code", "SEA",
                        "--destination-city", "Denver", "--destination-code", "DEN", "--date", "2027-01-20"],
                       capture_output=True, text=True, timeout=120, cwd=td, env={"WORKSPACE_DIR": td, "PATH": "/usr/bin:/bin"})
    tail = " ".join((p.stderr or p.stdout).split())[-300:]
    log("skill.py live run rc=", p.returncode, "| tail:", tail)

Path(sys.argv[1]).write_text("\n".join(OUT) + "\n")
