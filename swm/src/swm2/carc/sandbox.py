"""Run model-written ``transform(grid)`` programs, ONLY inside the namespace sandbox (``swm2.sandbox``, Linux).

``run_programs(sources, grids)`` starts one sandbox (no network, read-only root, private tmpfs, seccomp profile,
memory / pids cgroup, CPU and wall limits), loads each source in a namespace of its own and calls its ``transform`` on
a deep copy of every grid, each call under an interval timer. There is no fallback: where the sandbox cannot start
(macOS, no user namespaces, limits not enforceable) ``SandboxUnavailable`` is raised and nothing is executed.
"""
from __future__ import annotations

import json
from typing import Any

MARK = "@@CARC-RESULT@@"
CALL_S = 4.0            # one transform call
MAX_OUT_CHARS = 400_000

_CHILD = r'''
import sys, json, signal, copy, io
job = json.loads(sys.stdin.read())
real = sys.stdout
sys.stdout = io.StringIO()
class _T(BaseException):
    pass
def _alarm(*_a):
    raise _T()
signal.signal(signal.SIGALRM, _alarm)
def _err(e):
    import traceback
    tb = traceback.extract_tb(e.__traceback__)
    line = next((f"line {f.lineno}: {f.line}" for f in reversed(tb) if f.filename == "<skill>"), "")
    return (type(e).__name__ + ": " + str(e)[:200] + (" @ " + line if line else ""))[:400]
out = []
for source in job["sources"]:
    res = []
    try:
        signal.setitimer(signal.ITIMER_REAL, job["call_s"])
        ns = {"__name__": "skill"}
        exec(compile(source, "<skill>", "exec"), ns)
        f = ns["transform"]
        signal.setitimer(signal.ITIMER_REAL, 0)
    except _T:
        out.append([{"err": "timeout while loading the program"}] * len(job["grids"])); continue
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        out.append([{"err": "program does not load: " + _err(e)}] * len(job["grids"])); continue
    for g in job["grids"]:
        try:
            signal.setitimer(signal.ITIMER_REAL, job["call_s"])
            r = f(copy.deepcopy(g))
            signal.setitimer(signal.ITIMER_REAL, 0)
            if hasattr(r, "tolist"):
                r = r.tolist()
            r = [[c if isinstance(c, int) and not isinstance(c, bool) else int(c) for c in row] for row in r]
            res.append({"ok": r})
        except _T:
            res.append({"err": "timeout"})
        except BaseException as e:
            signal.setitimer(signal.ITIMER_REAL, 0)
            res.append({"err": _err(e)})
    out.append(res)
sys.stdout = real
print("\n" + job["mark"] + json.dumps(out))
'''


def valid_grid(g: Any) -> bool:
    """A rectangular list of lists of ints 0..9, 1..30 on each side (the environment's own rule for a grid)."""
    if not isinstance(g, list) or not 1 <= len(g) <= 30:
        return False
    if not all(isinstance(r, list) and 1 <= len(r) <= 30 for r in g) or len({len(r) for r in g}) != 1:
        return False
    return all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 9 for r in g for c in r)


def run_programs(sources: list[str], grids: list[Any], *, wall_s: float | None = None,
                 mem_mb: int = 192, call_s: float | None = None) -> list[list[tuple[Any, str | None]]]:
    """-> for each source, for each grid: (output grid, None) or (None, what went wrong). Raises
    ``SandboxUnavailable`` when the sandbox cannot run (never executes the code any other way)."""
    from swm2.sandbox.runner import Limits, SandboxSpec, run

    if not sources or not grids:
        return [[] for _ in sources]
    calls = len(sources) * (len(grids) + 1)
    wall = float(wall_s or min(120.0, 6.0 + CALL_S * calls))
    spec = SandboxSpec(
        argv=["/usr/bin/python3", "-I", "-S", "-B", "-c", _CHILD], proc=False, network=False, seccomp="skill",
        env={"PATH": "/usr/bin", "LANG": "C.UTF-8", "HOME": "/work", "TMPDIR": "/work"},
        limits=Limits(wall_s=wall, cpu_s=int(wall) + 1, mem_mb=mem_mb, as_mb=512, nproc=1, pids=16, fsize_mb=8,
                      nofile=32, tmp_mb=8))
    res = run(spec, input=json.dumps({"sources": sources, "grids": grids, "call_s": float(call_s or CALL_S), "mark": MARK}))
    out = res.stdout[-MAX_OUT_CHARS:] if res.stdout else ""
    at = out.rfind(MARK)
    if at < 0:
        why = "timeout" if res.timed_out else f"the program run died (exit {res.returncode}): {res.stderr.strip()[-200:]}"
        return [[(None, why)] * len(grids) for _ in sources]
    try:
        raw = json.loads(out[at + len(MARK):])
    except ValueError:
        return [[(None, "unreadable result")] * len(grids) for _ in sources]
    result = []
    for per in raw:
        row: list[tuple[Any, str | None]] = []
        for r in per:
            if "ok" in r:
                row.append((r["ok"], None) if valid_grid(r["ok"]) else
                           (None, "the returned value is not a valid grid (rectangular list of lists of ints 0..9, "
                                  "1..30 rows and columns)"))
            else:
                row.append((None, str(r.get("err"))))
        result.append(row)
    return result


def selftest() -> dict[str, Any]:
    """Three attempts that must fail inside the sandbox, and one program that must work."""
    probes = {
        "ok": "def transform(g):\n    return [r[::-1] for r in g]",
        "network": "import socket\ndef transform(g):\n    socket.create_connection(('1.1.1.1', 443), timeout=2)\n    return g",
        "hostfile": "import os\ndef transform(g):\n    return [[len(os.listdir('/home')) + len(os.listdir('/Users'))]]",
        "loop": "def transform(g):\n    while True:\n        pass",
        "env": "import os\ndef transform(g):\n    return [[1 if any('KEY' in k for k in os.environ) else 0]]",
    }
    res = run_programs(list(probes.values()), [[[1, 2], [3, 4]]])
    got = {k: r[0] for k, r in zip(probes, res)}
    return {"ok": got["ok"][0] == [[2, 1], [4, 3]], "network_blocked": got["network"][0] is None,
            "hostfile_blocked": got["hostfile"][0] is None, "loop_stopped": got["loop"][1] == "timeout",
            "env_clean": got["env"][0] == [[0]], "detail": {k: v[1] for k, v in got.items()}}


__all__ = ["run_programs", "selftest", "valid_grid"]
