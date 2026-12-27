"""Independent verification of the second cycle.  python -m swm2.discovery2.audit [--fast | --full] [--json] [--hook]

Reads the frozen contract (exact names, functions, arguments, splits, code and artifact hashes) and the raw records. No verdict is ever read from a file: scientific verdicts are recomputed by ``claims``.
Execution status  NOT STARTED | RUNNING | COMPLETE | INCOMPLETE | INVALID          Scientific status  SUPPORTED | UNSUPPORTED | INCONCLUSIVE | NOT TESTED
fast   records, identities, hashes, claims. Reproduction is reported as skipped.
full   additionally repeats jobs from their checkpoints and compares the numbers, runs the broken implementations and the causal checks.
Exit codes: 0 everything required is complete and valid (also when results are negative); 1 something is missing; 2 something is invalid; 3 a repeated measurement gave other numbers.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

from . import rec as R

CONTRACT = os.path.join(R.ROOT, "EXPERIMENT_CONTRACT.json")
HOOK = os.path.join(R.ROOT, ".hook_state.json")
_made = {}


def producers():
    """{artifact: {hash: job}} from the sealed records of all jobs that wrote artifacts."""
    key = (R.RUNS, os.path.getmtime(R.RUNS), len(os.listdir(R.RUNS)))
    if _made.get("key") != key:
        out = {}
        for f in os.listdir(R.RUNS):
            try:
                r = R.read_json(os.path.join(R.RUNS, f))
            except (ValueError, OSError):
                continue
            if isinstance(r, dict) and r.get("status") == "complete" and "seal" in r and R.body(r) == r["seal"]:
                for a, h in r.get("writes", {}).items():
                    out.setdefault(a, {})[h] = r["job"]
        _made.update(key=key, map=out)
    return _made["map"]


def where(fn):
    """Full name of a function under the module that defines it: ``kernel.measure`` may be the very function of ``nets``."""
    fn = fn if fn.startswith("swm2.") else "swm2.discovery2." + fn
    m, f = fn.rsplit(".", 1)
    try:
        q = getattr(importlib.import_module(m), f)
        return f"{q.__module__}.{q.__name__}"
    except (ImportError, AttributeError):
        return fn


def verify(job, frozen=None):
    """Everything that is wrong with the record of a required job. ``job``: its entry in the contract. Empty list = it counts."""
    p = R.path(job["job"])
    if not os.path.exists(p):
        return ["missing"]
    try:
        rec = R.get(job["job"])
    except ValueError:
        return ["unreadable"]
    out = R.problems(rec, job["job"])
    if out == ["empty or crashed"]:
        return out
    fn = where(job["fn"])
    if rec.get("fn") != fn:
        out.append(f"another function ran ({rec.get('fn')})")
    if json.loads(R.dumps(rec.get("kw"))) != json.loads(R.dumps(job.get("kw", {}))):
        out.append("other arguments (worlds, budgets or seeds) than required")
    if rec.get("split") != job["split"]:
        out.append(f"split {rec.get('split')} cannot stand for {job['split']}")
    f = frozen or {}
    if job["split"] == "confirm":
        if f.get("at") and rec.get("started", "") < f["at"]:
            out.append("older than the freeze")
        for m, h in rec.get("code", {}).items():
            if m in f.get("code", {}) and f["code"][m] != h:
                out.append(f"ran other code than the frozen one: {m}")
    for m in job.get("modules", ()):
        if m not in rec.get("code", {}):
            out.append(f"does not say which {m} it used")
    for a, h in rec.get("reads", {}).items():
        made = producers().get(a)
        if a in f.get("artifacts", {}) and f["artifacts"][a] != h:
            out.append(f"read another {a} than the frozen one")
        elif made and h not in made:
            out.append(f"read a {a} that no recorded job produced (stale or exchanged)")
    return out


def duplicates(names):
    """Independent replicates must not be the same measurement under two names."""
    seen, out = {}, []
    for n in names:
        if R.done(n):
            r = R.get(n)
            k = R.digest({"kw": {a: b for a, b in r["kw"].items() if a != "tag"}, "fn": r["fn"], "reads": r["reads"], "result": r["result"]})
            if k in seen:
                out.append(f"{n} repeats {seen[k]}")
            seen[k] = n
    return out


def live():
    out = set()
    for q in os.listdir("/proc"):
        if q.isdigit():
            try:
                c = open(f"/proc/{q}/cmdline").read().split("\0")
            except OSError:
                continue
            if len(c) > 3 and c[1].endswith("run.py") and c[2] == "one":
                out.add(c[3])
    return out


def execution(jobs, frozen):
    """Status of one experiment from the state of every required job."""
    bad = {j["job"]: v for j in jobs if (v := verify(j, frozen))}
    miss = [k for k, v in bad.items() if v == ["missing"]]
    wrong = {k: v for k, v in bad.items() if v != ["missing"]}
    dup = duplicates([j["job"] for j in jobs])
    n = len(jobs)
    s = "INVALID" if wrong or dup else "COMPLETE" if not miss else "RUNNING" if live() & set(miss) else "NOT STARTED" if len(miss) == n else "INCOMPLETE"
    if n == 0:
        s = "NOT STARTED"
    return {"status": s, "required": n, "valid": n - len(bad), "missing": miss[:6] + (["..."] if len(miss) > 6 else []), "invalid": dict(list(wrong.items())[:6]), "duplicates": dup[:6]}


def contract_problems(c):
    """The contract carries its own seal and the hash of the judge; loosening a threshold afterwards breaks the seal."""
    out = []
    if c.get("seal") != R.digest({k: v for k, v in c.items() if k not in ("seal",)}):
        out.append("the contract was changed after it was sealed")
    f = c.get("frozen", {})
    for m, h in f.get("code", {}).items():
        if R.code_hash(m) != h:
            out.append(f"frozen code changed: {m}")
    for a, h in f.get("artifacts", {}).items():
        if not os.path.exists(R.art(a)):
            out.append(f"frozen artifact missing: {a}")
        elif R.file_hash(R.art(a)) != h:
            out.append(f"frozen artifact changed: {a}")
    for j, h in f.get("records", {}).items():
        if not os.path.exists(R.path(j)) or R.file_hash(R.path(j)) != h:
            out.append(f"frozen development record missing or changed: {j}")
    return out


def close(a, b, tol=1e-6):
    """Largest difference between two results, over all numbers in them."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return np.inf
        return max([close(a[k], b[k]) for k in a if not str(k).startswith(("train_s", "seconds", "wall"))], default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        return np.inf if len(a) != len(b) else max([close(x, y) for x, y in zip(a, b)], default=0.0)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) if np.isfinite([a, b]).all() else float(a != b)
    return 0.0 if a == b else np.inf


def repeat(name):
    """Run a recorded measurement again from its checkpoints, without touching the record. Returns the largest difference."""
    r = R.get(name)
    m, f = r["fn"].rsplit(".", 1)
    new = getattr(importlib.import_module(m), f)(**r["kw"])
    return close(json.loads(R.dumps(r["result"])), json.loads(R.dumps(new)))


def run(full=False, contract=None, only=None):
    c = contract or R.read_json(CONTRACT)
    f = c.get("frozen", {})
    out = {"mode": "full" if full else "fast", "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "contract": contract_problems(c), "experiments": {}, "claims": {}}
    for e, v in c["experiments"].items():
        out["experiments"][e] = {"question": v["question"], **execution(v["jobs"], f)}
        ext = v.get("external")                                                              # a genuinely external limit is written down with what it would take
        if ext and out["experiments"][e]["status"] in ("INCOMPLETE", "NOT STARTED"):
            out["experiments"][e]["external limit"] = ext
    from . import claims
    state = {e: v["status"] for e, v in out["experiments"].items()}
    for k, v in c.get("claims", {}).items():
        need = v["experiments"]
        if any(state.get(e) == "INVALID" for e in need) or out["contract"]:
            out["claims"][k] = {"question": v["question"], "status": "NOT TESTED", "why": "a required experiment or the contract is invalid"}
        elif any(state.get(e) != "COMPLETE" for e in need):
            out["claims"][k] = {"question": v["question"], "status": "NOT TESTED", "why": "required experiments are not complete: " + ", ".join(e for e in need if state.get(e) != "COMPLETE")}
        else:
            out["claims"][k] = {"question": v["question"], **claims.judge(k, v)}
    if full:
        out["reproduction"] = {}
        for n in only or c.get("repeat", []):
            try:
                d = repeat(n)
                out["reproduction"][n] = {"largest difference": float(d), "same": bool(d <= c.get("tolerance", 1e-6))}
            except Exception as e:                                                           # noqa: BLE001
                out["reproduction"][n] = {"error": repr(e)[:200], "same": False}
        from . import broken
        z = broken.matrix(**c.get("matrix", {}))
        out["broken implementations"] = {k: z[k] for k in ("caught", "of", "false", "healthy tests")} | {"missed": [k for k, v in z["hit"].items() if not v[0]], "false alarms": [k for k, v in z["false alarms"].items() if v[0]]}
    else:
        out["reproduction"] = "skipped in fast mode: nothing was recomputed from checkpoints"
    out["exit"] = code(out)
    return out


def code(out):
    s = [v["status"] for v in out["experiments"].values() if "external limit" not in v]
    if out["contract"] or "INVALID" in s:
        return 2
    if isinstance(out["reproduction"], dict) and not all(v["same"] for v in out["reproduction"].values()):
        return 3
    if "broken implementations" in out and out["broken implementations"]["missed"]:
        return 3
    return 1 if any(x != "COMPLETE" for x in s) else 0


def hook(event=None, out=None, state=HOOK, limit=2):
    """For a Stop hook of this project. Blocks only for work that is really open, at most ``limit`` times for the same open work, never for a negative result or an external limit."""
    event = event or {}
    try:
        out = out or run()
    except FileNotFoundError:
        return {"message": "no contract yet, nothing to check"}
    ex = out["experiments"]
    todo = [f"{e}: {v['status']}, {v['valid']} of {v['required']} records" + (f", e.g. {v['missing'][0]}" if v["missing"] else "") + (f", invalid: {next(iter(v['invalid'].items()))}" if v["invalid"] else "")
            for e, v in ex.items() if v["status"] != "COMPLETE" and "external limit" not in v] + out["contract"]
    limits = [f"{e}: {v['external limit']}" for e, v in ex.items() if "external limit" in v]
    neg = [k for k, v in out["claims"].items() if v["status"] in ("UNSUPPORTED", "INCONCLUSIVE")]
    note = (f"{len(neg)} claims without support (valid results, no reason to go on). " if neg else "") + (f"External limits: {'; '.join(limits)}. " if limits else "")
    if not todo:
        return {"message": "all required experiments are complete. " + note}
    if any(v["status"] == "RUNNING" for v in ex.values()):
        return {"message": "jobs are still running. " + note + "Open: " + "; ".join(todo[:3])}
    key = R.digest(sorted(todo))
    try:
        old = json.load(open(state))
    except (OSError, ValueError):
        old = {}
    n = old.get("n", 0) + 1 if old.get("key") == key else 1
    json.dump({"key": key, "n": n}, open(state, "w"))
    if n > limit or event.get("stop_hook_active") and n > 1:
        return {"message": f"still open, asked {n - 1} times without progress, so not blocking again: " + "; ".join(todo[:3])}
    return {"decision": "block", "reason": "Open obligations: " + "; ".join(todo[:6]) + ". " + note}


def text(out):
    L = [f"audit ({out['mode']}) {out['at']}"] + ["CONTRACT: " + p for p in out["contract"]]
    for e, v in out["experiments"].items():
        L.append(f"{e:4s} {v['status']:12s} {v['valid']}/{v['required']}  {v['question']}" + (f"  [limit: {v['external limit']}]" if "external limit" in v else ""))
        L += [f"       {k}: {'; '.join(p)[:200]}" for k, p in v["invalid"].items()] + [f"       {d}" for d in v["duplicates"]]
    for k, v in out["claims"].items():
        L.append(f"{k:>3s} {v['status']:12s} {v['question']}" + (f"  | {v.get('best') or v.get('why')}"))
    r = out["reproduction"]
    L += [r] if isinstance(r, str) else [f"repeated {k}: {v}" for k, v in r.items()]
    if "broken implementations" in out:
        L.append(f"broken implementations: {out['broken implementations']}")
    return "\n".join(L + [f"exit {out['exit']}"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("fast", "full", "json", "hook"):
        p.add_argument("--" + k, action="store_true")
    a = p.parse_args(argv)
    if a.hook:
        try:
            ev = json.loads(sys.stdin.read() or "{}") if not sys.stdin.isatty() else {}
        except ValueError:
            ev = {}
        print(json.dumps(hook(ev)))
        return 0
    out = run(a.full)
    print(json.dumps(out, indent=1, default=str) if a.json else text(out))
    return out["exit"]


if __name__ == "__main__":
    sys.exit(main())
