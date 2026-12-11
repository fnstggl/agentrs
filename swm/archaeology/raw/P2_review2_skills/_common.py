"""Shared helpers for the SECOND independent skills-ladder review (writes only under this directory's out/).

No LLM call anywhere: candidates enter through the pipeline's own synthesis entry point with a deterministic fake
model (mechanics mode, ``allow_fake=True``), or, for provenance, through hand-built call-log / ledger files that live
under out/. Every candidate gets a FRESH library (its own directory), never one mutated in place.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))
PILOT = TRACK / "results" / "ab_pilot_swm_s0"
SMOKE = TRACK / "archaeology" / "raw" / "P2_skills_impl" / "p2dev_skills_smoke"
LEDGER = TRACK / "results" / "cost_ledger.jsonl"          # READ ONLY (LedgerIndex never writes)
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

GMAIL_PAYLOAD = SMOKE / "library_revalidated" / "entries" / "skill" / "s-send-gmail-message-v1.payload.json"
SLACK_PAYLOAD = SMOKE / "library_revalidated" / "entries" / "skill" / "s-notify-slack-of-asana-task-v1.payload.json"
SMOKE_REC = json.loads(GMAIL_PAYLOAD.read_text())
SLACK_REC = json.loads(SLACK_PAYLOAD.read_text())
GMAIL_CODE = SMOKE_REC["code"]
GMAIL_ARGS = [c for c in SMOKE_REC["regression_cases"] if c["level"] == "L1"][0]["args"]
GMAIL_UNIT = "ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#18"
SLACK_CODE = SLACK_REC["code"]
SLACK_ARGS = [c for c in SLACK_REC["regression_cases"] if c["level"] == "L1"][0]["args"]
SLACK_UNIT = "ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#30"


def task_name_from_file(p: Path) -> str:
    m = re.match(r"(?:learn|test)_\d+_([a-z]+)_(.+)$", p.stem)
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def dump(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str, ensure_ascii=False))
    return path


def fresh_dir(p: Path) -> Path:
    shutil.rmtree(p, ignore_errors=True)
    p.mkdir(parents=True)
    return p


class FakeLLM:
    """Deterministic stand-in for swm.llm.LLMClient.chat: returns the queued text (no network, no spend)."""
    alias = "fake-adversary"

    def __init__(self, text: str):
        self.text = text

    def chat(self, messages, *, purpose, max_tokens=4096, meta=None, **kw):
        from swm.llm import ChatResult, Usage
        return ChatResult(self.text, "", Usage(calls=1), {"choices": [{"finish_reason": "stop"}]})


def answer(name: str, code: str, replay_args: dict) -> str:
    return json.dumps({"name": name, "doc": f"{name} (adversarial test candidate)", "code": code,
                       "replay_args": replay_args, "arg_provenance": {k: "trace" for k in replay_args}})


def gmail_variant(name: str, *edits: tuple[str, str], base: str | None = None) -> str:
    code = (base or GMAIL_CODE).replace("def send_gmail_message(", f"def {name}(")
    for old, new in edits:
        assert old in code, (name, old)
        code = code.replace(old, new)
    return code


_WORLD: dict = {}


def world():
    """Adapter, dev-only trace store and validator (shared, read-only); libraries are made per candidate."""
    if _WORLD:
        return _WORLD
    from swm2.skills.ab import ABSkillEnv, is_dev
    from swm2.skills.capture import TraceStore, from_v1_trajectory
    ad = ABSkillEnv()
    store = TraceStore()
    for p in sorted((PILOT / "trajectories").glob("*.json")):
        name = task_name_from_file(p)
        assert is_dev(name), name                      # checked before the file is opened
        store.add(from_v1_trajectory(p))
    _WORLD.update(ad=ad, store=store)
    return _WORLD


def stage_of(a: dict, status: str) -> str:
    from swm2.skills.record import ADMITTED
    reasons = a.get("reasons") or []
    if status in ADMITTED:
        return status
    if a.get("gate_passed") is False:
        return "S"
    if any(v != "pass" for _, v, _ in a.get("l1") or []) or any("declared write effect" in r for r in reasons):
        return "L1"
    if any(r.startswith("held at candidate") for r in reasons):
        return "hold"
    if any(r.startswith("L2 blocked") for r in reasons):
        return "L2 (blocked)"
    return "candidate"


def run_fresh(label: str, unit: str, name: str, code: str, args: dict, odir: Path, *, kit_cls=None,
              audit: bool = True, **kw) -> dict:
    """synthesize (fake model) -> propose -> admit, in a FRESH mechanics-mode library under ``odir/label``."""
    import time
    from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator
    from swm2.skills.learner_tools import SkillsKit
    w = world()
    d = fresh_dir(odir / label)
    log = LLMCallLog(d / "llm_calls_FAKE.jsonl")
    lib = SkillLibrary.open(d / "library", log, allow_fake=True, ledger=LEDGER)
    val = Validator(w["ad"], run_id="p2review2_" + label, audit=AuditLog(d / "audit.jsonl") if audit else None,
                    audit_reference=audit)
    K = kit_cls or SkillsKit
    t0 = time.time()
    kit = K(lib, w["ad"], FakeLLM(answer(name, code, args)), log, val, traces=w["store"],
            learner_run="p2review2", **kw)
    s = kit.synthesize(unit)
    if not s.get("ok"):
        return {"label": label, "stage": "synthesis", "status": "not stored", "detail": s}
    a = kit.admit(name)
    rec = lib.current(name)
    audit_rows = []
    if audit and (d / "audit.jsonl").exists():
        for line in (d / "audit.jsonl").read_text().splitlines():
            r = json.loads(line)
            audit_rows.append({"case": r.get("case_id"), "verdict": r.get("verdict"),
                               "harness_consistent": r.get("harness_consistent")})
    return {"label": label, "unit": unit, "status": rec.status, "route": rec.route_default,
            "stage": stage_of(a, rec.status), "origin": rec.provenance.origin,
            "gate_rejections": a.get("rejections"), "holds": a.get("holds"), "reasons": a.get("reasons"),
            "l1": a.get("l1"), "l2": a.get("l2"), "flags": a.get("flags"),
            "post_kinds": sorted({e.post_kind for e in rec.effects if e.write}),
            "effects": [e.key for e in rec.effects],
            "l2_args": [c.args for c in rec.regression_cases if c.level == "L2"][:4],
            "l2_unbound": (rec.meta.get("l2_unbound") or [])[:4], "audit": audit_rows,
            "wall_s": round(time.time() - t0, 1)}
