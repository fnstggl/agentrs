"""Answer-assembly skills for the Continual Learning Bench adapter (switch ``assemble``).

For requests whose result is a function of what has ACCUMULATED (the system-kept evidence of the MAP entities, see
``Stores.observe``), the learner writes an ASSEMBLER: a small deterministic Python program

    stdin : one JSON object {"t_now": N, "request": "<text of the current request>",
                             "entities": {name: {"text": ..., "n": occurrences, "first": t, "last": t, "ts": [...],
                                                 "props": {property: [values, oldest first]}}}}
    stdout: one JSON object with the fields of the reply

The program runs ONLY in the sandbox (``swm2.sandbox``: own namespaces, no network, memory / cpu / wall limits); when
the sandbox is unavailable nothing runs and the executor works without an assembled result. It never runs on the host.

Versions are kept. A new version becomes active only if, on the current evidence and each of the last few requests,
it runs, is deterministic and its output validates against the reply schema. Nothing here needs graded feedback; what
feedback there is, is recorded per version. Diagnostics shown to the learner (not gates): how stable the output is
from one recent request to the next, how many items it lists, and how many of the numbers the newest request showed
re-appear in it. Nothing in this module knows a benchmark task.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from typing import Any

KEEP_REQUESTS = 4
CODE_CHARS = 6000
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def evidence_view(stores: Any, t_now: int) -> dict[str, Any]:
    out = {}
    for k, e in stores.state["map"].items():
        ob = e.get("obs")
        if ob and ob.get("n"):
            out[k] = {"text": e.get("text", "")[:300], "n": ob["n"], "first": ob["first"], "last": ob["ts"][-1],
                      "ts": list(ob["ts"]), "props": {p: list(v) for p, v in ob["props"].items()}}
    return out


def run_code(code: str, payload: dict[str, Any], wall_s: float = 10.0) -> tuple[Any, str]:
    """-> (parsed JSON object | None, error text). Sandbox only."""
    try:
        from swm2.sandbox import Limits, SandboxSpec, run
    except Exception as e:  # noqa: BLE001
        return None, f"sandbox unavailable: {e}"
    with tempfile.TemporaryDirectory(prefix="swm-asm-") as d:
        os.chmod(d, 0o755)
        path = os.path.join(d, "assembler.py")
        with open(path, "w") as f:
            f.write(code)
        os.chmod(path, 0o644)
        try:
            res = run(SandboxSpec(argv=["/usr/bin/python3", "-I", path], readonly=[d], network=False, seccomp="skill",
                                  limits=Limits(wall_s=wall_s, cpu_s=int(wall_s), mem_mb=256, pids=32, nproc=32)),
                      input=json.dumps(payload))
        except Exception as e:  # noqa: BLE001 -- SandboxUnavailable and anything else: nothing ran
            return None, f"sandbox unavailable: {' '.join(str(e).split())[:200]}"
    if res.returncode != 0:
        return None, f"exit {res.returncode}{' (timed out)' if res.timed_out else ''}: {res.stderr.strip()[-600:]}"
    try:
        obj = json.loads(res.stdout.strip().splitlines()[-1]) if res.stdout.strip() else None
    except ValueError:
        return None, f"stdout is not one JSON object: {res.stdout.strip()[:200]}"
    if not isinstance(obj, dict):
        return None, "stdout is not one JSON object"
    return obj, ""


def _numbers(x: Any) -> list[float]:
    if isinstance(x, bool) or x is None:
        return []
    if isinstance(x, (int, float)):
        return [round(float(x), 3)]
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in _numbers(v)]
    return []


def _similar(a: Any, b: Any) -> float:
    A, B = sorted(_numbers(a)), sorted(_numbers(b))
    if not A and not B:
        return 1.0 if a == b else 0.0
    sa, sb = set(A), set(B)
    return round(len(sa & sb) / max(1, len(sa | sb)), 3)


def assemble(stores: Any, request: str, t_now: int, schema: Any, fields: list[str]) -> tuple[Any, str]:
    """The active assembler on the current evidence and ``request`` -> (reply fields | None, why not)."""
    asm = stores.state.get("assembler") or {}
    cur = next((v for v in asm.get("versions", []) if v["v"] == asm.get("active")), None)
    if cur is None:
        return None, "no active assembler"
    obj, err = run_code(cur["code"], {"t_now": t_now, "request": request, "entities": evidence_view(stores, t_now)})
    if obj is None:
        cur["failures"] = cur.get("failures", 0) + 1
        cur["last_error"] = err[:300]
        return None, err
    try:
        schema.model_validate({f: obj[f] for f in fields if f in obj})
    except Exception as e:  # noqa: BLE001
        cur["failures"] = cur.get("failures", 0) + 1
        cur["last_error"] = f"output does not fit the reply schema: {' '.join(str(e).split())[:200]}"
        return None, cur["last_error"]
    return {f: obj[f] for f in fields if f in obj}, ""


def propose(stores: Any, code: str, note: str, t: int) -> tuple[bool, str]:
    """A new version from the learner: validated, then activated (the previous one is kept as 'replaced')."""
    st = stores.state
    code = str(code or "")
    if not code.strip() or len(code) > CODE_CHARS:
        return False, f"the program must be non-empty and at most {CODE_CHARS} characters"
    schema, fields = getattr(stores, "reply_schema", (None, []))
    recent = [r for r in st.get("recent", [])][-KEEP_REQUESTS:]
    if schema is None or not recent:
        return False, "no request has been served yet in this run: nothing to validate against"
    ev = evidence_view(stores, t)
    outs, problems = [], []
    for r in recent:
        payload = {"t_now": r["t"], "request": r["request"], "entities": ev}
        obj, err = run_code(code, payload)
        if obj is None:
            problems.append(f"on the request t={r['t']}: {err}")
            break
        try:
            schema.model_validate({f: obj[f] for f in fields if f in obj})
        except Exception as e:  # noqa: BLE001
            problems.append(f"on the request t={r['t']}: output does not fit the reply schema "
                            f"({' '.join(str(e).split())[:300]}); fields required: {fields}")
            break
        outs.append(obj)
    if not problems and outs:
        again, _ = run_code(code, {"t_now": recent[-1]["t"], "request": recent[-1]["request"], "entities": ev})
        if again != outs[-1]:
            problems.append("not deterministic: two runs on the same input gave different outputs")
    asm = st.setdefault("assembler", {"versions": [], "active": None})
    n = len(asm["versions"]) + 1
    if problems:
        asm["versions"].append({"v": n, "t": t, "status": "rejected", "code": code, "note": str(note)[:200],
                                "problems": problems})
        asm["versions"] = asm["versions"][-8:]
        return False, f"version {n} NOT activated: " + "; ".join(problems) + (
            f". Version {asm['active']} stays active." if asm.get("active") else "")
    stab = [_similar(a, b) for a, b in zip(outs, outs[1:])]
    shown = set(_numbers([float(x) for x in _NUM.findall(_newest_part(recent))]))
    outn = _numbers(outs[-1])
    near = sum(1 for x in shown if any(abs(x - y) <= max(0.05 * abs(y), 1e-9) for y in outn))
    diag = {"validated_on_requests": [r["t"] for r in recent], "entities_with_evidence": len(ev),
            "output_numbers": len(outn), "stability_between_recent_requests": stab,
            "numbers_of_newest_request_found_in_output": f"{near} of {len(shown)}"}
    for v in asm["versions"]:
        if v["status"] == "active":
            v["status"] = "replaced"
    asm["versions"].append({"v": n, "t": t, "status": "active", "code": code, "note": str(note)[:200], "diag": diag,
                            "accepted": 0, "adjusted": 0, "outcomes": [], "failures": 0})
    asm["versions"] = asm["versions"][-8:]
    asm["active"] = n
    return True, (f"version {n} is active. Diagnostics (not gates): {json.dumps(diag)}. Its output for the newest "
                  f"request: {json.dumps(outs[-1])[:1500]}")


def _newest_part(recent: list[dict[str, Any]]) -> str:
    if len(recent) < 2:
        return recent[-1]["request"]
    old = {ln.strip() for ln in recent[-2]["request"].splitlines()}
    return "\n".join(ln for ln in recent[-1]["request"].splitlines() if ln.strip() not in old)


def status_text(stores: Any) -> str:
    """For the learner's material: the active version, its use so far, its code."""
    asm = stores.state.get("assembler") or {}
    cur = next((v for v in asm.get("versions", []) if v["v"] == asm.get("active")), None)
    if cur is None:
        rej = [v for v in asm.get("versions", []) if v["status"] == "rejected"][-1:]
        n = len(evidence_view(stores, 0))
        return ("ASSEMBLER: none active." + (f" Last rejected attempt: {rej[0]['problems']}" if rej else "") + (
            f" {n} MAP entities carry recorded evidence and the agent is still assembling its replies by reading the "
            "memory. If the requests of this stream ask for the same kind of result each time, installing an "
            "assembler (assembler_set) is the most valuable write of this session: do it now, then refine it in "
            "later sessions." if n >= 3 else ""))
    oc = cur.get("outcomes", [])
    return (f"ASSEMBLER: version {cur['v']} active since t={cur['t']}; the agent submitted its output unchanged "
            f"{cur.get('accepted', 0)} times and deviated {cur.get('adjusted', 0)} times"
            + (f" (reasons given: {cur.get('reasons', [])[-3:]})" if cur.get("reasons") else "")
            + (f"; graded outcomes when used: {oc[-8:]}" if oc else "")
            + (f"; run failures: {cur['failures']} (last: {cur.get('last_error', '')})" if cur.get("failures") else "")
            + f"\nIts program:\n{cur['code']}")


__all__ = ["assemble", "evidence_view", "propose", "run_code", "status_text"]
