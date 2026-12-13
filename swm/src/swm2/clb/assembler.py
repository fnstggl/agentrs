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
CODE_CHARS = 10000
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
    if isinstance(x, str):
        return [round(float(n), 3) for n in _NUM.findall(x)][:200]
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
    if st.get("shell"):
        return _propose_container(stores, code, note, t)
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
    n = max([v["v"] for v in asm["versions"]], default=0) + 1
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
    warn = []
    if len(shown) >= 3 and near == 0:
        warn.append(f"WARNING: the output contains NONE of the {len(shown)} numbers the newest request showed -- a "
                    "result that ignores the newest observations entirely is suspect; check what the program does "
                    "with the current request and with recently recorded occurrences")
    if stab and min(stab) < 0.5:
        warn.append("WARNING: on the SAME evidence the output changed by more than half from one recent request to "
                    f"the next (stability {stab}); only the parts that describe the current request should move")
    diag["warnings"] = warn
    _activate(asm, {"v": n, "t": t, "status": "active", "code": code, "note": str(note)[:200], "diag": diag,
                    "accepted": 0, "adjusted": 0, "outcomes": [], "failures": 0})
    return True, (f"version {n} is active. " + " ".join(warn) + f" Diagnostics (not gates): {json.dumps(diag)}. "
                  f"Its output for the newest request: {json.dumps(outs[-1])[:1500]}")


def _activate(asm: dict[str, Any], version: dict[str, Any]) -> None:
    for v in asm["versions"]:
        if v["status"] == "active":
            v["status"] = "replaced"
    asm["versions"].append(version)
    keep = [v for v in asm["versions"] if v.get("outcomes")][-4:]       # versions with a record are not forgotten
    asm["versions"] = [v for v in asm["versions"] if v in keep or v in asm["versions"][-6:]]
    asm["active"] = version["v"]


def _propose_container(stores: Any, code: str, note: str, t: int) -> tuple[bool, str]:
    """Where the agent works by running commands, the program runs in the environment's own container as the first
    action of a request (``container_command``); here it is only checked to be valid Python, in the sandbox. Its
    first use is its probation: a failure there rejects it and brings the best earlier version back."""
    asm = stores.state.setdefault("assembler", {"versions": [], "active": None})
    n = max([v["v"] for v in asm["versions"]], default=0) + 1
    obj, err = run_code("import json,sys\nsrc=json.load(sys.stdin)['code']\ncompile(src,'assembler.py','exec')\n"
                        "print(json.dumps({'ok':True}))\n", {"code": code})
    if obj is None:
        asm["versions"].append({"v": n, "t": t, "status": "rejected", "code": code, "note": str(note)[:200],
                                "problems": [err[:300]]})
        return False, f"version {n} NOT activated: it is not valid Python ({err[:300]})"
    _activate(asm, {"v": n, "t": t, "status": "active", "code": code, "note": str(note)[:200], "diag": {"probation": True},
                    "accepted": 0, "adjusted": 0, "outcomes": [], "failures": 0, "runs": 0})
    return True, (f"version {n} is active on probation: the system runs it as the first action of the next request, "
                  "in the agent's working directory. If it fails there or its output does not fit the reply, it is "
                  "withdrawn and the best earlier version returns.")


def container_command(stores: Any, request: str, t_now: int) -> tuple[str, int] | None:
    """The shell command that runs the active version in the agent's working directory (None: nothing active)."""
    asm = stores.state.get("assembler") or {}
    cur = next((v for v in asm.get("versions", []) if v["v"] == asm.get("active")), None)
    if cur is None:
        return None
    payload = json.dumps({"t_now": t_now, "request": request, "entities": evidence_view(stores, t_now)})
    if "SWM_ASM_EOF" in cur["code"] or "SWM_ASM_EOF" in payload:
        return None
    cmd = ("mkdir -p .swm_assembler && cat > .swm_assembler/assembler.py <<'SWM_ASM_EOF'\n" + cur["code"].rstrip("\n")
           + "\nSWM_ASM_EOF\ncat > .swm_assembler/request.json <<'SWM_ASM_EOF'\n" + payload + "\nSWM_ASM_EOF\n"
           "python3 .swm_assembler/assembler.py < .swm_assembler/request.json")
    cur["runs"] = cur.get("runs", 0) + 1
    return cmd, cur["v"]


def fits_final(stores: Any, out: dict[str, Any]) -> str:
    """"" when the program's printed object carries the fields of the FINAL reply as far as the stream has shown
    them; otherwise what is wrong (round 4: programs printed a reply for an intermediate step and could never be
    accepted)."""
    ff = stores.state.get("final_fields") or []
    if ff and not all(f in out for f in ff):
        return (f"it printed an object with the fields {sorted(out)[:6]}, but the final result of a request has the "
                f"fields {ff}: print exactly that object (the complete final result), nothing for intermediate steps")
    return ""


def parse_output(obs: str) -> Any:
    """The JSON object the program printed, from the environment's rendering of a command result (None: none)."""
    text = str(obs)
    if re.search(r"<returncode>\s*-?[1-9]", text):
        return None
    m = re.search(r"<output>(.*?)</output>", text, re.S)
    body = (m.group(1) if m else text).strip()
    for cand in [body] + body.splitlines()[::-1]:
        cand = cand.strip()
        if cand.startswith("{"):
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    return None


def withdraw(stores: Any, why: str) -> str:
    """The active version failed: mark it and bring back the earlier version with the best recorded outcomes."""
    asm = stores.state.get("assembler") or {}
    cur = next((v for v in asm.get("versions", []) if v["v"] == asm.get("active")), None)
    if cur is None:
        return ""
    cur["failures"] = cur.get("failures", 0) + 1
    cur["last_error"] = why[:300]
    return _fall_back(asm, cur, "withdrawn", why)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _fall_back(asm: dict[str, Any], cur: dict[str, Any], status: str, why: str) -> str:
    cur["status"] = status
    cur["why"] = why[:300]
    prev = [v for v in asm["versions"] if v is not cur and v.get("outcomes") and v["status"] in ("replaced", "active")]
    best = max(prev, key=lambda v: _mean(v["outcomes"]), default=None)
    if best is not None:
        best["status"] = "active"
        asm["active"] = best["v"]
        msg = f"version {cur['v']} {status} ({why[:120]}); version {best['v']} (mean outcome {_mean(best['outcomes']):.3f}) is active again"
    else:
        asm["active"] = None
        msg = f"version {cur['v']} {status} ({why[:120]}); no earlier version with a record: none is active"
    asm.setdefault("log", []).append(msg)
    asm["log"] = asm["log"][-6:]
    return msg


def record_outcome(stores: Any, accepted: bool, score: float | None, margin: float = 0.03) -> str:
    """Graded feedback for the request just served. Kept per version when its output was submitted; the agent's own
    results are kept apart. A version whose recorded outcomes are worse than those of an earlier version (or, with no
    earlier version, than the agent's own recent results) by more than ``margin`` is rolled back. -> what happened."""
    asm = stores.state.get("assembler") or {}
    if score is None:
        return ""
    if not accepted:
        asm["own_outcomes"] = (asm.get("own_outcomes", []) + [score])[-8:]
        return ""
    cur = next((v for v in asm.get("versions", []) if v["v"] == asm.get("active")), None)
    if cur is None:
        return ""
    cur.setdefault("outcomes", []).append(score)
    prev = [v for v in asm["versions"] if v is not cur and v.get("outcomes") and v["status"] == "replaced"]
    ref = max((_mean(v["outcomes"]) for v in prev), default=None)
    if ref is None and len(asm.get("own_outcomes", [])) >= 2 and len(cur["outcomes"]) >= 2:
        ref = _mean(asm["own_outcomes"][-4:])
    if ref is not None and _mean(cur["outcomes"]) < ref - margin:
        return _fall_back(asm, cur, "rolled_back", f"mean outcome {_mean(cur['outcomes']):.3f} against {ref:.3f} before")
    return ""


# ---------------------------------------------------------------- presenter: compute and present, never decide
def check_table(out: Any, ev: dict[str, Any], t_now: int) -> list[str]:
    """Mechanical check of a presenter's output against the raw evidence -> problems ([] = it tells the truth).
    Every entity with recorded occurrences must have a row; a row's count must be the recorded count, its
    opportunities between the count and the requests since first seen, its last sighting the recorded one, and every
    typical value inside the middle half of the recorded values of that property."""
    rows = out.get("rows") if isinstance(out, dict) else None
    if not isinstance(rows, list):
        return ['the output must be {"rows": [...], "current": "..."}']
    seen, bad = set(), []
    for r in rows:
        name = r.get("entity") if isinstance(r, dict) else None
        e = ev.get(name)
        if e is None:
            bad.append(f"row for {name!r}: no such entity with recorded occurrences")
            continue
        seen.add(name)
        opp = t_now - e["first"] + 1
        if r.get("n") != e["n"]:
            bad.append(f"{name}: n is {r.get('n')}, recorded {e['n']}")
        if not isinstance(r.get("of"), (int, float)) or not (e["n"] <= r["of"] <= max(opp, e["n"])):
            bad.append(f"{name}: 'of' is {r.get('of')}, must lie between n={e['n']} and the {opp} requests since first seen")
        if r.get("last") != e["last"]:
            bad.append(f"{name}: last is {r.get('last')}, recorded {e['last']}")
        for p, v in (r.get("values") or {}).items():
            vals = sorted(e["props"].get(p, []))
            if not vals or not isinstance(v, (int, float)):
                bad.append(f"{name}: value for unknown property {p!r}")
                continue
            lo, hi = vals[int(0.25 * (len(vals) - 1))], vals[-(int(0.25 * (len(vals) - 1)) + 1)]
            if not (lo - 1e-6 <= v <= hi + 1e-6):
                bad.append(f"{name}.{p}: {v} is outside the middle half of the recorded values ({lo}..{hi})")
    missing = [k for k in ev if k not in seen]
    if missing:
        bad.append(f"no row for {missing[:6]}: every entity with recorded occurrences gets a row -- the table never "
                   "leaves anything out, the agent decides")
    return bad[:6]


def table_text(out: dict[str, Any]) -> str:
    f = lambda x: f"{x:.2f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)  # noqa: E731
    lines = []
    for r in out["rows"]:
        vals = "; ".join(f"{p} {f(v)}" for p, v in (r.get("values") or {}).items())
        note = " ".join(str(r.get("note") or "").split())[:90]
        lines.append(f"- {r['entity']}: seen {r['n']} of {f(r['of'])} (last t={r['last']}); {vals}" + (f" | {note}" if note else ""))
    cur = " ".join(str(out.get("current") or "").split())[:700]
    return "\n".join(lines) + (f"\nTHIS REQUEST: {cur}" if cur else "")


def present(stores: Any, request: str, t_now: int) -> tuple[str | None, str]:
    """The active presenter's table for this request, checked against the evidence -> (text | None, why not)."""
    pr = stores.state.get("presenter") or {}
    if not pr.get("code"):
        return None, "no presenter"
    ev = evidence_view(stores, t_now)
    out, err = run_code(pr["code"], {"t_now": t_now, "request": request, "entities": ev})
    bad = [err] if out is None else check_table(out, ev, t_now)
    if bad:
        pr["failures"] = pr.get("failures", 0) + 1
        pr["last_error"] = "; ".join(bad)[:400]
        return None, pr["last_error"]
    pr["shown"] = pr.get("shown", 0) + 1
    return table_text(out), ""


def propose_presenter(stores: Any, code: str, note: str, t: int) -> tuple[bool, str]:
    st = stores.state
    code = str(code or "")
    if not code.strip() or len(code) > CODE_CHARS:
        return False, f"the program must be non-empty and at most {CODE_CHARS} characters"
    recent = st.get("recent", [])[-2:]
    if not recent:
        return False, "no request has been served yet in this run: nothing to check against"
    ev = evidence_view(stores, t)
    out = None
    for r in recent:
        out, err = run_code(code, {"t_now": t, "request": r["request"], "entities": ev})
        bad = [err] if out is None else check_table(out, ev, t)
        if bad:
            st.setdefault("presenter", {}).update(rejected=st.get("presenter", {}).get("rejected", 0) + 1,
                                                  last_rejection="; ".join(bad)[:400])
            return False, "NOT installed -- the table does not agree with the recorded evidence: " + "; ".join(bad)
    old = st.get("presenter") or {}
    st["presenter"] = {"code": code, "note": str(note)[:200], "t": t, "v": old.get("v", 0) + 1, "shown": 0, "failures": 0,
                       "rejected": old.get("rejected", 0)}
    return True, (f"presenter version {st['presenter']['v']} installed; its table for the newest request:\n"
                  + table_text(out)[:1800])


def presenter_status(stores: Any) -> str:
    pr = stores.state.get("presenter") or {}
    if not pr.get("code"):
        n = len(evidence_view(stores, 0))
        return ("PRESENTER: none installed." + (f" Last rejection: {pr['last_rejection']}" if pr.get("last_rejection") else "")
                + (f" {n} MAP entities carry recorded evidence: install a presenter (presenter_set) now." if n >= 3 else ""))
    return (f"PRESENTER: version {pr['v']} since t={pr['t']}, shown to the agent {pr.get('shown', 0)} times"
            + (f"; its check against the evidence failed {pr['failures']} times (last: {pr.get('last_error', '')}) -- then "
               "the agent got the raw statistics instead: repair it" if pr.get("failures") else "")
            + f"\nIts program:\n{pr['code']}")


def _newest_part(recent: list[dict[str, Any]]) -> str:
    if len(recent) < 2:
        return recent[-1]["request"]
    old = {ln.strip() for ln in recent[-2]["request"].splitlines()}
    return "\n".join(ln for ln in recent[-1]["request"].splitlines() if ln.strip() not in old)


def status_text(stores: Any) -> str:
    """For the learner's material: the active version, its use so far, its code."""
    asm = stores.state.get("assembler") or {}
    cur = next((v for v in asm.get("versions", []) if v["v"] == asm.get("active")), None)
    hist = "".join(f"\nASSEMBLER history: {m}" for m in asm.get("log", [])[-3:])
    if stores.state.get("shell") and stores.state.get("final_fields"):
        hist += f"\nThe FINAL reply of a request in this stream has the fields {stores.state['final_fields']}."
    if stores.state.get("shell"):
        hist += ("\n(This environment runs the agent's commands: the system runs the assembler as the first action "
                 "of each request, in the agent's working directory. The program may read the files there; it must "
                 "find them and their columns at run time, because names can differ from request to request, and "
                 "print the complete final result as ONE JSON object in the form the request finally asks for.)")
    if cur is None:
        rej = [v for v in asm.get("versions", []) if v["status"] in ("rejected", "withdrawn", "rolled_back")][-1:]
        if rej:
            hist += (f"\nThe last version that was dropped ({rej[0]['status']}: "
                     f"{rej[0].get('why') or rej[0].get('problems')}):\n{rej[0]['code']}")
        n = len(evidence_view(stores, 0))
        return ("ASSEMBLER: none active." + (f" Last dropped attempt: {rej[0].get('problems') or rej[0].get('why')}" if rej else "") + (
            f" {n} MAP entities carry recorded evidence and the agent is still assembling its replies by reading the "
            "memory. If the requests of this stream ask for the same kind of result each time, installing an "
            "assembler (assembler_set) is the most valuable write of this session: do it now, then refine it in "
            "later sessions." if n >= 3 else "") + (
            " The agent is recomputing the same kind of result with fresh commands in every request. If the requests "
            "of this stream ask for the same kind of result each time, turn the procedure that worked into an "
            "assembler program now (assembler_set), then refine it." if stores.state.get("shell") and len(stores.state.get("episodes", [])) >= 1 else "") + hist)
    oc = cur.get("outcomes", [])
    return (f"ASSEMBLER: version {cur['v']} active since t={cur['t']}; the agent submitted its output unchanged "
            f"{cur.get('accepted', 0)} times and deviated {cur.get('adjusted', 0)} times"
            + (f" (reasons given: {cur.get('reasons', [])[-3:]})" if cur.get("reasons") else "")
            + (f"; graded outcomes when used: {oc[-8:]}" if oc else "")
            + (f"; run failures: {cur['failures']} (last: {cur.get('last_error', '')})" if cur.get("failures") else "")
            + (f"\nWARNINGS at activation: {cur['diag']['warnings']}" if cur.get("diag", {}).get("warnings") else "")
            + hist + f"\nIts program:\n{cur['code']}")


__all__ = ["check_table", "fits_final", "present", "presenter_status", "propose_presenter", "table_text", "assemble", "container_command", "evidence_view", "parse_output", "propose", "record_outcome", "run_code",
           "status_text", "withdraw"]
