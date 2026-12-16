"""Run a proposed policy program on a list of requests inside ``swm2.sandbox`` (Linux VM only): no network, private
tmpfs, read-only system, seccomp filter of learned skills, memory / pids / wall limits. Generated code is never
executed in the calling process, and this module refuses to fall back to an unsandboxed run."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from swm2.sandbox import Limits, SandboxSpec, run

CHILD = Path(__file__).with_name("_child.py")
CHILD_INSIDE = "/synth_child.py"
PYTHON = "/usr/bin/python3"


def run_program(source: str, requests: list[dict[str, Any]], *, per_call_s: float = 1.0,
                wall_s: float = 60.0) -> list[dict[str, Any]]:
    spec = SandboxSpec(argv=[PYTHON, "-I", "-S", "-B", CHILD_INSIDE], binds=[(str(CHILD), CHILD_INSIDE, False)],
                       proc=False, env={"PATH": "/usr/bin", "LANG": "C.UTF-8", "HOME": "/work", "TMPDIR": "/work"},
                       limits=Limits(wall_s=wall_s, cpu_s=int(wall_s), mem_mb=512, nproc=16, pids=32, fsize_mb=8,
                                     nofile=64, tmp_mb=16), seccomp="skill")
    res = run(spec, input=json.dumps({"source": source, "requests": requests, "per_call_s": per_call_s}))
    if res.returncode != 0:
        why = "timeout" if res.timed_out else (res.stderr or "").strip().splitlines()[-1:] or ["no output"]
        return [{"err": f"sandbox exit {res.returncode}: {why if isinstance(why, str) else why[0][:200]}"}
                for _ in requests]
    try:
        out = json.loads(res.stdout)
    except ValueError:
        return [{"err": "program wrote to stdout / no result"} for _ in requests]
    return out if isinstance(out, list) and len(out) == len(requests) else [{"err": "bad result"} for _ in requests]
