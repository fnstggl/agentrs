"""Run model-written predictive programs ONLY inside the namespace sandbox (``swm2.sandbox``: no network, read-only
root, private tmpfs, seccomp, memory / pid / CPU / wall limits). There is no fallback: if the sandbox cannot start,
``SandboxUnavailable`` (from the runner) propagates and nothing is executed.

Inside, every program is executed in a namespace of its own whose ``__import__`` admits only ``math``; every call to
``fit`` / ``predict`` runs under an interval timer. A program (the agent's predictive model or a mechanism schema) is

    def fit(history): -> params | None
    def predict(history, settings, params): -> {target: float}

with ``history`` a list of public tick records {"t", "settings", "readings", "revenue", "cost"}. The namespace holds
the shared helper library (``HELPERS``: identical for every arm) and, for an experienced agent, its schema library as
``<ID>_fit`` / ``<ID>_predict`` callables.

Operations of one job (for each program):
  preq      for t in [from, to): params = fit(H[:t]); predict(H[:t], H[t].settings, params)  (refit every tick)
  heldout   params = fit(F[:fit_n]) once; for t in [from, to) of history P: predict(P[:t], P[t].settings, params)
  rollout   params = fit(F[:fit_n]); for each candidate settings, roll ``steps`` ticks forward feeding predictions back
"""
from __future__ import annotations

import json
import math
from typing import Any

MARK = "@@GMLCRU-RESULT@@"
FIT_S = 2.0
PRED_S = 0.25
MAX_OUT = 4_000_000

HELPERS = r'''
import math

def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0

def std(xs):
    xs = [float(x) for x in xs if x is not None]
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

def value(rec, name):
    """The value of a lever (settings), gauge (readings), 'revenue' or 'cost' in one tick record."""
    if name in rec["settings"]:
        return float(rec["settings"][name])
    if name in rec["readings"]:
        return float(rec["readings"][name])
    return float(rec[name])

def series(history, name):
    return [value(r, name) for r in history]

def unit(name, x):
    """A lever value scaled to [0, 1] by its public range."""
    for lv in SPEC["levers"]:
        if lv["name"] == name:
            span = float(lv["max"]) - float(lv["min"])
            return (float(x) - float(lv["min"])) / span if span > 0 else 0.0
    raise KeyError(name)

def persist(history):
    """Persistence: every target at its last observed value (0.0 with no history)."""
    if not history:
        return {k: 0.0 for k in TARGETS}
    return {k: value(history[-1], k) for k in TARGETS}

def lstsq(X, y, ridge=1e-6):
    """Ridge least squares: coefficients b minimising |X b - y|^2 + ridge |b|^2 (X: list of rows)."""
    n = len(X[0]) if X else 0
    if n == 0:
        return []
    A = [[0.0] * n for _ in range(n)]
    c = [0.0] * n
    for row, yy in zip(X, y):
        for i in range(n):
            ri = row[i]
            if ri:
                c[i] += ri * yy
                Ai = A[i]
                for j in range(n):
                    Ai[j] += ri * row[j]
    for i in range(n):
        A[i][i] += ridge
    for i in range(n):                       # Gaussian elimination, partial pivoting
        p = max(range(i, n), key=lambda r: abs(A[r][i]))
        A[i], A[p] = A[p], A[i]
        c[i], c[p] = c[p], c[i]
        if abs(A[i][i]) < 1e-12:
            continue
        for r in range(i + 1, n):
            f = A[r][i] / A[i][i]
            if f:
                for j in range(i, n):
                    A[r][j] -= f * A[i][j]
                c[r] -= f * c[i]
    b = [0.0] * n
    for i in range(n - 1, -1, -1):
        if abs(A[i][i]) < 1e-12:
            b[i] = 0.0
            continue
        b[i] = (c[i] - sum(A[i][j] * b[j] for j in range(i + 1, n))) / A[i][i]
    return b

def dot(b, x):
    return sum(bi * xi for bi, xi in zip(b, x))
'''

HELPER_DOC = """Defined for you in the program's namespace (do not redefine): SPEC (dict: "levers" [{"name","min","max",
"default","integer"}], "gauges" [names], "targets" [names]), LEVERS, GAUGES, TARGETS (lists of names);
mean(xs), std(xs), value(rec, name), series(history, name), unit(lever, x) -> [0,1], persist(history) -> {target:
last value}, lstsq(X, y, ridge=1e-6) -> coefficients, dot(b, x)."""

_CHILD = r'''
import sys, json, signal, math, builtins
job = json.loads(sys.stdin.read())
real = sys.stdout
import io
sys.stdout = io.StringIO()
class _T(BaseException):
    pass
def _alarm(*_a):
    raise _T()
signal.signal(signal.SIGALRM, _alarm)
def _err(e):
    import traceback
    tb = traceback.extract_tb(e.__traceback__)
    line = next((f"line {f.lineno}: {(f.line or '').strip()}" for f in reversed(tb) if f.filename == "<program>"), "")
    return (type(e).__name__ + ": " + str(e)[:200] + (" @ " + line if line else ""))[:400]
_real_import = builtins.__import__
def _imp(name, globals=None, locals=None, fromlist=(), level=0):
    if name != "math":
        raise ImportError("only `import math` is allowed (requested %r)" % name)
    return _real_import(name, globals, locals, fromlist, level)
_B = dict(builtins.__dict__)
_B["__import__"] = _imp
for k in ("open", "input", "breakpoint", "exit", "quit", "help"):
    _B.pop(k, None)
SPEC = job["spec"]
TARGETS = list(SPEC["targets"])
def timed(s, f, *a):
    signal.setitimer(signal.ITIMER_REAL, s)
    try:
        return f(*a)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
def clean(p):
    if not isinstance(p, dict):
        raise TypeError("predict must return a dict {target: float}, got %s" % type(p).__name__)
    out = {}
    for k in TARGETS:
        v = p.get(k)
        try:
            v = float(v)
        except Exception:
            v = None
        if v is not None and not math.isfinite(v):
            v = None
        out[k] = v
    return out
def base_ns():
    ns = {"__name__": "program", "__builtins__": _B, "SPEC": SPEC, "TARGETS": TARGETS,
          "LEVERS": [lv["name"] for lv in SPEC["levers"]], "GAUGES": list(SPEC["gauges"])}
    exec(compile(job["helpers"], "<helpers>", "exec"), ns)
    for alias, code in job["library"]:
        try:
            exec(compile(code, "<library>", "exec"), ns)
        except BaseException as e:
            ns[alias + "_fit"] = None
            ns[alias + "_predict"] = None
    return ns
H = job["hists"]
out = []
for src in job["programs"]:
    res = {"load": None, "ops": []}
    try:
        ns = base_ns()
        signal.setitimer(signal.ITIMER_REAL, job["fit_s"])
        exec(compile(src, "<program>", "exec"), ns)
        signal.setitimer(signal.ITIMER_REAL, 0)
        fit, predict = ns["fit"], ns["predict"]
    except _T:
        res["load"] = "timeout while loading the program"; out.append(res); continue
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        res["load"] = "program does not load: " + _err(e); out.append(res); continue
    for op in job["ops"]:
        r = []
        try:
            if op["op"] == "preq":
                h = H[op["hist"]]
                for t in range(op["from"], op["to"]):
                    try:
                        params = timed(job["fit_s"], fit, [dict(x) for x in h[:t]])
                        p = timed(job["pred_s"], predict, [dict(x) for x in h[:t]], dict(h[t]["settings"]), params)
                        r.append({"p": clean(p)})
                    except _T:
                        r.append({"err": "timeout"})
                    except BaseException as e:
                        r.append({"err": _err(e)})
            elif op["op"] == "heldout":
                f = H[op["fit_hist"]]
                try:
                    params = timed(job["fit_s"], fit, [dict(x) for x in f[:op["fit_n"]]])
                    ferr = None
                except _T:
                    ferr = "fit timeout"
                except BaseException as e:
                    ferr = "fit: " + _err(e)
                h = H[op["hist"]]
                for t in range(op["from"], op["to"]):
                    if ferr:
                        r.append({"err": ferr}); continue
                    try:
                        p = timed(job["pred_s"], predict, [dict(x) for x in h[:t]], dict(h[t]["settings"]), params)
                        r.append({"p": clean(p)})
                    except _T:
                        r.append({"err": "timeout"})
                    except BaseException as e:
                        r.append({"err": _err(e)})
            elif op["op"] == "rollout":
                f = H[op["fit_hist"]][:op["fit_n"]]
                try:
                    params = timed(job["fit_s"], fit, [dict(x) for x in f])
                    ferr = None
                except _T:
                    ferr = "fit timeout"
                except BaseException as e:
                    ferr = "fit: " + _err(e)
                for cand in op["cands"]:
                    if ferr:
                        r.append({"err": ferr}); continue
                    hist = [dict(x) for x in f]
                    traj = []
                    try:
                        for k in range(op["steps"]):
                            p = clean(timed(job["pred_s"], predict, [dict(x) for x in hist], dict(cand), params))
                            last = hist[-1]
                            rd = {g: (p[g] if p[g] is not None else last["readings"][g]) for g in SPEC["gauges"]}
                            rec = {"t": last["t"] + 1, "settings": dict(cand), "readings": rd,
                                   "revenue": p["revenue"] if p["revenue"] is not None else last["revenue"],
                                   "cost": p["cost"] if p["cost"] is not None else last["cost"]}
                            hist.append(rec)
                            traj.append({"revenue": rec["revenue"], "cost": rec["cost"]})
                        r.append({"traj": traj})
                    except _T:
                        r.append({"err": "timeout"})
                    except BaseException as e:
                        r.append({"err": _err(e)})
        except BaseException as e:
            r = [{"err": "op failed: " + _err(e)}]
        res["ops"].append(r)
    out.append(res)
sys.stdout = real
print("\n" + job["mark"] + json.dumps(out))
'''


def library_entry(alias: str, code: str) -> str:
    """A schema as two callables ``<alias>_fit(history)``, ``<alias>_predict(history, settings, params)``; its own
    helpers stay local to a factory, so schemas never collide with each other or with the program."""
    body = "\n".join("    " + ln if ln.strip() else ln for ln in code.rstrip().splitlines())
    return (f"def _gml_{alias}():\n{body}\n    return fit, predict\n\n"
            f"{alias}_fit, {alias}_predict = _gml_{alias}()\n")


def _n_calls(ops: list[dict]) -> tuple[int, int]:
    """(fit calls, predict calls) of one program's ops."""
    nf = npred = 0
    for op in ops:
        if op["op"] == "preq":
            nf += max(0, op["to"] - op["from"])
            npred += max(0, op["to"] - op["from"])
        elif op["op"] == "heldout":
            nf += 1
            npred += max(0, op["to"] - op["from"])
        elif op["op"] == "rollout":
            nf += 1
            npred += len(op["cands"]) * op["steps"]
    return nf, npred


def run_job(programs: list[str], spec: dict, hists: dict[str, list[dict]], ops: list[dict],
            library: list[tuple[str, str]] | None = None, *, fit_s: float = FIT_S, pred_s: float = PRED_S,
            wall_s: float | None = None) -> list[dict]:
    """-> per program: {"load": error | None, "ops": [per op: list of {"p": {target: float|None}} | {"traj": [...]}
    | {"err": str}]}. Raises the runner's SandboxUnavailable when the sandbox cannot run (never runs code otherwise)."""
    from swm2.sandbox.runner import Limits, SandboxSpec, run

    if not programs:
        return []
    lib = [(alias, library_entry(alias, code)) for alias, code in (library or [])]
    nf, npred = _n_calls(ops)
    # the worst case of the per-call timers (every call running to its limit) plus start-up: never cuts a legal job
    wall = float(wall_s or min(1800.0, 20.0 + len(programs) * (fit_s * (nf + 1) + pred_s * npred + 0.5 * len(lib))))
    sb = SandboxSpec(
        argv=["/usr/bin/python3", "-I", "-S", "-B", "-c", _CHILD], proc=False, network=False, seccomp="skill",
        env={"PATH": "/usr/bin", "LANG": "C.UTF-8", "HOME": "/work", "TMPDIR": "/work"},
        limits=Limits(wall_s=wall, cpu_s=int(wall) + 1, mem_mb=384, as_mb=768, nproc=1, pids=16, fsize_mb=8,
                      nofile=32, tmp_mb=8))
    job = {"programs": programs, "spec": spec, "hists": hists, "ops": ops, "library": lib, "helpers": HELPERS,
           "fit_s": float(fit_s), "pred_s": float(pred_s), "mark": MARK}
    res = run(sb, input=json.dumps(job))
    out = res.stdout[-MAX_OUT:] if res.stdout else ""
    at = out.rfind(MARK)
    if at < 0:
        why = "timeout" if getattr(res, "timed_out", False) else \
            f"the program run died (exit {res.returncode}): {(res.stderr or '').strip()[-200:]}"
        return [{"load": why, "ops": []} for _ in programs]
    try:
        raw = json.loads(out[at + len(MARK):])
    except ValueError:
        return [{"load": "unreadable result", "ops": []} for _ in programs]
    return raw


def first_error(result: dict) -> str | None:
    """The first error message of one program's result (load error or a failed call), or None."""
    if result.get("load"):
        return str(result["load"])
    for op in result.get("ops", []):
        for r in op:
            if "err" in r:
                return str(r["err"])
    return None


def n_errors(op_result: list[dict]) -> int:
    return sum(1 for r in op_result if "err" in r)


def finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


__all__ = ["HELPERS", "HELPER_DOC", "run_job", "library_entry", "first_error", "n_errors", "finite"]
