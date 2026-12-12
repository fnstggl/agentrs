#!/usr/bin/env python3
"""SWM3 acceptance check for the skill kind (replaces the ``kinds_blocked: ["skill"]`` exemption of criterion A in
experiments/p2/acceptance.py, which is frozen and only REPORTED skills).

    PYTHONPATH=src python experiments/swm3/accept_skills.py --root <system root> [--allow-fake] [--backend interp]

Exit codes:  0 PASS  |  1 FAIL  |  77 BLOCKED (no skill backend can run here; the reason is printed).

PASS needs, on the given system root, at least ONE skill that satisfies all of:

  1. admitted THROUGH THE LIBRARY API: its stored status is supported by its provenance (the learner's logged LLM
     call), its evidence (static gate, L1, >= 2 distinct L2 instances) and its lifecycle history
     (``SkillLibrary.status_errors``). A status written into the entry by hand fails here;
  2. resolvable REAL-INSTANCE evidence: every counted L2 pass names a regression case of the record on an instance
     other than its source, whose arguments come from a captured trace that resolves in ``traces.jsonl`` (or from a
     logged argument-proposer call), and whose audit record, if it names one, resolves in ``audit.jsonl``.
     Analyst fixtures and synthetic practice never count;
  3. a first-class contract with non-empty preconditions AND postconditions that parse as predicates and whose
     last validation on its own cases held;
  4. at least one RECORDED successful use on the execute route with the preconditions checked and the
     postconditions checked TRUE (an L3 evidence item written by ``SkillsPlugin.settle``);
  5. survival of a reload: a fresh process that opens the same root finds the same admitted set (same record ids,
     statuses, code and contract digests) and the skill still verifies there.

``--allow-fake`` is for mechanics runs (fake-model provenance): the report then says ``"mechanics_only": true`` and
such a pass is NOT evidence that a skill was learned.

Layout: ``<root>/knowledge`` (the repository) and ``<root>/skills`` (llm_calls.jsonl, audit.jsonl, traces.jsonl), as
written by swm2.core.system + swm2.skills.component; ``--repo`` / ``--data`` override them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
SRC = HERE.parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

PASS, FAIL, BLOCKED = 0, 1, 77


def _paths(args: argparse.Namespace) -> tuple[Path, Path]:
    root = Path(args.root)
    return (Path(args.repo) if args.repo else root / "knowledge"), (Path(args.data) if args.data else root / "skills")


def _open(args: argparse.Namespace):
    from swm2.knowledge import Repository
    from swm2.skills.library import SkillLibrary
    from swm2.skills.llmlog import LLMCallLog
    repo, data = _paths(args)
    if not (repo / "repo.json").exists():
        raise FileNotFoundError(f"no knowledge repository at {repo}")
    return SkillLibrary(Repository.open(repo), LLMCallLog(data / "llm_calls.jsonl"), ledger=args.ledger or None,
                        allow_fake=bool(args.allow_fake))


def _admitted_digest(lib) -> dict[str, str]:
    return {r.record_id: hashlib.sha256(json.dumps([r.status, r.digest, r.contract_digest, len(r.history)])
                                        .encode()).hexdigest()[:16] for r in lib.admitted()}


def _trace_ids(data: Path) -> set[str] | None:
    p = data / "traces.jsonl"
    if not p.exists():
        return None
    out = set()
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                out.add(str(json.loads(line).get("trace_id")))
            except ValueError:
                continue
    return out


def _audit_ids(data: Path) -> set[str] | None:
    p = data / "audit.jsonl"
    if not p.exists():
        return None
    return {str(json.loads(x).get("audit_id")) for x in p.read_text().splitlines() if x.strip()}


def check_skill(lib, rec, traces: set[str] | None, audits: set[str] | None) -> dict:
    """The five per-skill criteria -> {criterion: {ok, why}}."""
    from swm2.skills import predicates as P
    from swm2.skills.record import L2_MIN_INSTANCES
    out: dict[str, dict] = {}
    errs = lib.status_errors(rec)
    out["admitted_through_library_api"] = {"ok": not errs, "why": errs[:4]}
    # 2. resolvable real-instance evidence
    by_id = {c.case_id: c for c in rec.regression_cases}
    source = {c.instance_ref for c in rec.regression_cases if c.level == "L1"}
    real, why = set(), []
    for e in rec.evidence_at("L2"):
        c = by_id.get(e.case)
        if c is None or c.level != "L2" or not c.instance_ref or c.instance_ref in source:
            why.append(f"{e.case}: does not resolve to an L2 regression case on another instance")
            continue
        src = str(c.source or "")
        if src.startswith("trace:"):
            tid = src[len("trace:"):].rsplit("#", 1)[0]
            if traces is None:
                why.append(f"{e.case}: traces.jsonl not found, the source trace cannot be resolved")
                continue
            if tid not in traces:
                why.append(f"{e.case}: source trace {tid!r} is not in traces.jsonl")
                continue
        elif src.startswith("proposer:"):
            cid = src[len("proposer:"):]
            if lib.call_log is None or lib.call_log.get(cid) is None:
                why.append(f"{e.case}: argument-proposer call {cid!r} is not in the call log")
                continue
        else:
            why.append(f"{e.case}: source {src[:60]!r} is not a captured trace or a logged proposal (fixtures and "
                       "synthetic practice never count)")
            continue
        aid = (e.audit or {}).get("audit_id")
        if aid and audits is not None and aid not in audits:
            why.append(f"{e.case}: audit record {aid} does not resolve")
            continue
        real.add(c.instance_ref)
    out["resolvable_real_instance_evidence"] = {"ok": len(real) >= L2_MIN_INSTANCES,
                                                "why": why[:4], "instances": sorted(real)}
    # 3. contract
    c = rec.contract or {}
    cwhy = []
    for part in ("pre", "post"):
        if not c.get(part):
            cwhy.append(f"no {part}conditions")
        for x in c.get(part) or []:
            try:
                P.parse(x.get("pred"))
            except Exception as e:  # noqa: BLE001
                cwhy.append(f"{part}: not a predicate ({e})"[:160])
    val = (c.get("validation") or [{}])[-1]
    if c and not val.get("ok"):
        cwhy.append("the contract's last validation on its own cases did not hold")
    out["contract_with_pre_and_post"] = {"ok": bool(c) and not cwhy, "why": cwhy[:4],
                                         "version": c.get("version"), "pre": len(c.get("pre") or []),
                                         "post": len(c.get("post") or [])}
    # 4. a recorded successful execute-route use with postconditions TRUE
    uses = [e for e in rec.evidence_at("L3") if (e.detail or {}).get("route") == "execute"
            and (e.detail or {}).get("post") == "TRUE" and ((e.detail or {}).get("pre_check") or {}).get("allow")
            and (e.detail or {}).get("ok")]
    out["execute_use_with_postconditions_true"] = {"ok": bool(uses), "n": len(uses),
                                                   "why": [] if uses else ["no L3 pass with route execute and "
                                                                           "postconditions TRUE"]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--backend", default="")
    ap.add_argument("--allow-fake", action="store_true", help="mechanics runs only: accept fake-model provenance")
    ap.add_argument("--emit-digest", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.emit_digest:                                           # the reload child: open, verify, print
        lib = _open(args)
        print(json.dumps({"digest": _admitted_digest(lib),
                          "verified": sorted(r.record_id for r in lib.admitted() if not lib.status_errors(r))}))
        return PASS

    report: dict = {"check": "swm3.accept_skills", "root": str(args.root), "mechanics_only": bool(args.allow_fake)}

    def done(code: int, verdict: str, reason: str = "") -> int:
        report.update(verdict=verdict, exit_code=code, reason=reason)
        print(json.dumps(report, indent=1, default=str))
        return code

    from swm2.skills.sandbox_exec import backend_status, select_backend
    try:
        backend = select_backend(args.backend or None)
        usable, why = backend_status(backend)
    except ValueError as e:
        backend, usable, why = args.backend, False, str(e)
    report["backend"] = backend
    if not usable:
        return done(BLOCKED, "BLOCKED", f"no skill backend available: {backend!r} cannot run here ({why})")
    try:
        lib = _open(args)
    except Exception as e:  # noqa: BLE001
        return done(FAIL, "FAIL", f"the system root has no readable skill library: {type(e).__name__}: {e}")
    from swm2.skills.record import ADMITTED
    _repo, data = _paths(args)
    traces, audits = _trace_ids(data), _audit_ids(data)
    stored = lib.records(ADMITTED)                                 # by STORED status: what the files claim
    report["by_stored_status"] = {}
    for r in lib.records():
        report["by_stored_status"][r.status] = report["by_stored_status"].get(r.status, 0) + 1
    report["skills"] = {}
    passing = []
    for rec in stored:
        res = check_skill(lib, rec, traces, audits)
        report["skills"][rec.record_id] = {"status": rec.status, "lifecycle": lib.lifecycle(rec),
                                           "origin": rec.provenance.origin, **res}
        if all(v["ok"] for v in res.values()):
            passing.append(rec.record_id)
    report["passing_before_reload"] = passing
    if not stored:
        return done(FAIL, "FAIL", "no admitted skill (only candidates, or none): the skill kind is not exercised")
    if not passing:
        return done(FAIL, "FAIL", "no admitted skill satisfies every criterion (see skills.*)")
    # 5. survival of a reload, in a fresh process
    cmd = [sys.executable, str(HERE), "--root", str(args.root), "--emit-digest"]
    for k in ("repo", "data", "ledger"):
        if getattr(args, k):
            cmd += [f"--{k}", getattr(args, k)]
    if args.allow_fake:
        cmd.append("--allow-fake")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(SRC)] + [p for p in os.environ.get("PYTHONPATH", "")
                                                                   .split(os.pathsep) if p])}
    child = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    try:
        again = json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return done(FAIL, "FAIL", f"reload failed: {child.stderr[-400:]}")
    same = again["digest"] == _admitted_digest(lib)
    survived = [p for p in passing if p in again["verified"] and same]
    report["reload"] = {"ok": bool(survived), "same_admitted_set": same, "survived": survived}
    if not survived:
        return done(FAIL, "FAIL", "the admitted skills did not survive a reload in a fresh process")
    report["passing"] = survived
    return done(PASS, "PASS", f"{len(survived)} skill(s) admitted through the library API with real-instance "
                              "evidence, a contract, a verified execute-route use, and reload survival"
                + (" (MECHANICS ONLY: fake-model provenance)" if args.allow_fake else ""))


if __name__ == "__main__":
    sys.exit(main())
