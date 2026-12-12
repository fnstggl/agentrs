"""SWM3 audit round 2, item 4 (skills): tests of the REPAIRS (the reproducers are tests/swm2/audit2/test_audit2_skills*.py
and are not edited). What is here goes beyond the reproducers: stronger forgeries, the integrity anchor, the run log,
the migration, the single enforcement entry point, a truth table per leaf predicate, the non-vacuity rules, and one
test per mutant of the audit's list that truly survived (see swm3_mutants.py: every mutant must be killed).

MECHANICS ONLY (scripted fake model, the record-workflow toy, backend ``interp``); no LLM, no network.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import json
import shutil
import time
from pathlib import Path

import pytest

from swm.agent import Task

from swm2.skills import anchor, enforce, lifecycle, planner
from swm2.skills import predicates as P
from swm2.skills import skill_contract as sc
from swm2.skills.admission import migrate_unverified
from swm2.skills.capture import Trace, TraceStep
from swm2.skills.fakes import TemplateSkillWriter
from swm2.skills.learner_tools import SkillsKit
from swm2.skills.library import SkillLibrary
from swm2.skills.llmlog import LLMCallLog
from swm2.skills.mining import MinedPattern, collapse, field_variants, mine
from swm2.skills.plugin import SkillsPlugin
from swm2.skills.record import EvidenceItem, RegressionCase, SkillRecord, StatusError

from swm2_skills_toy import ToyAdapter, ToyEnv
from swm3_flow_toy import (PUBLISH_WEAK, SCHEMAS, UNITS, Ctx, FlowAdapter, FlowEnv, World, answer, record_entity)

BACKEND = "interp"
SRC = Path(__file__).resolve().parents[3] / "src" / "swm2" / "skills"
PUB = {"record_id": "rec_p7", "channel": "press"}
TASK = Task(id="flow.p", instruction="Publish record rec_p7 to channel press.")
COMPOSITE = "seq_approve_record_publish_record"


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("swm3_repairs_base")
    w = World(root, BACKEND)
    w.traces.save(root / "traces.jsonl")
    w.learn_all(("approve_record", "publish_record", "unlock_record", "publish_weak", "touch_record"))
    kit = SkillsKit(w.lib, w.ad, TemplateSkillWriter(), w.log, w.val, traces=w.traces, learner_run="swm3_flow")
    out = kit.synthesize_sequence("seq:flowrun/flow.t1#1,4")
    assert out["ok"] and out["name"] == COMPOSITE, out
    assert kit.admit(COMPOSITE)["status"] == "admitted_L2"
    return root


@pytest.fixture()
def world(base, tmp_path):
    shutil.copytree(base, tmp_path / "w")
    return World(tmp_path / "w", BACKEND)


def plugin(w, **kw):
    return SkillsPlugin(w.lib, w.ad, run_id="repairs", backend=BACKEND, **kw)


def writes(env) -> list[str]:
    return [a for a, _ in env.log if a != "get_record"]


def hand_edit(lib, rec) -> None:
    with lib.repo.transaction("hand edit", author="someone") as tx:
        tx.put(lib._entry(rec))


def decision(res) -> dict:
    return json.loads(res.observation.split("\nDECISION: ", 1)[1])


def L(action, args, ok, obs, write=False):
    return {"action": action, "args": args, "verdict": "executed", "ok": ok, "key": action, "write": write,
            "obs": obs if isinstance(obs, str) else json.dumps(obs)}


# ================================================================================================ SK-01: derived status
def test_a_forged_chain_with_fabricated_evidence_and_run_ids_is_not_admitted(tmp_path):
    """Stronger than the reproducer: the forger keeps a CORRECT (unkeyed) hash chain through every rung, writes
    evidence rows that name run ids, and appends matching lines to the run log -- everything a writer of the root
    can produce without the anchor key."""
    w = World(tmp_path, BACKEND)
    src, step, replay = UNITS["publish_record"]
    assert w.kit([answer("publish_record", src, replay)]).synthesize(f"flowrun/flow.t1#{step}")["ok"]
    cand = w.lib.current("publish_record")
    f = copy.deepcopy(cand)
    f.regression_cases = [RegressionCase("c-l1", "flow.t1", replay, "L1", "trace:flowrun/flow.t1#4"),
                          RegressionCase("c-l2a", "flow.t2", replay, "L2", "trace:flowrun/flow.t2#4"),
                          RegressionCase("c-l2b", "flow.t3", replay, "L2", "trace:flowrun/flow.t3#4")]
    rows = []
    for level, case in (("S", ""), ("L1", "c-l1"), ("L2", "c-l2a"), ("L2", "c-l2b")):
        body = {"id": f"vr-forged-{level}-{case}", "ts": time.time(), "record_id": f.record_id,
                "code_digest": f.digest, "level": level, "case": case, "verdict": "pass", "backend": BACKEND,
                "run_id": "forged", "log_digest": anchor.digest([]), "detail": {}, "key_id": "000000000000"}
        rows.append({**body, "mac": anchor.mac(b"a key the forger made up " * 2, "skills.run", body)})
        f.evidence.append(EvidenceItem(level, case, "pass", detail={"run": {"id": body["id"],
                                                                            "log_digest": body["log_digest"]}}))
    with open(w.lib.runs.path, "a") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    for to, code in (("admitted_L1", "ADMIT_L1"), ("admitted_L2", "ADMIT_L2")):
        f.history.append(lifecycle.make_event(f, f.history, kind="transition", frm=f.status, to=to, code=code,
                                              reason="forged", view_from="CANDIDATE", view_to="ACTIVE"))
        f.status = to
    f.route_default = "execute"
    f.meta = {**f.meta, "anchor": {"alg": anchor.ALG, "key_id": "000000000000", "mac": "0" * 64}}
    hand_edit(w.lib, f)
    w2 = World(tmp_path, BACKEND)
    stored = w2.lib.get("publish_record", 1)
    assert stored.status == "admitted_L2" and lifecycle.verify_history(stored) == []     # the chain itself is fine
    errs = w2.lib.status_errors(stored)
    assert any("integrity anchor" in e for e in errs)
    assert sum("does not resolve to a recorded validation run" in e for e in errs) == 4
    assert any("does not verify under this library's anchor key" in e for e in errs)
    assert w2.lib.admitted() == [] and plugin(w2).tools(TASK) == []
    env = FlowEnv("flow.p")
    res = plugin(w2).invoke(Ctx(env), "publish_record", PUB)
    assert not res.ok and decision(res)["code"] == "STATUS_NOT_VERIFIED" and env.log == []


def test_every_counted_evidence_item_resolves_to_a_run_of_this_record_and_code(world):
    lib = world.lib
    rec = lib.current("publish_record")
    assert lib.status_errors(rec) == []
    rows = lib.runs.rows(rec.record_id)
    assert {r["level"] for r in rows} >= {"S", "L1", "L2", "C"} and all(r["code_digest"] == rec.digest for r in rows)
    l2 = [e for e in rec.evidence_at("L2")]
    row, why = lib.resolve_evidence(rec, l2[0])
    assert row is not None and why == "" and row["backend"] == BACKEND and row["case"] == l2[0].case
    assert len(row["log_digest"]) == 64 and row["detail"]["instance"] in ("flow.t2", "flow.t3")
    # (c) the code digest: the same evidence under other code does not count
    other = copy.deepcopy(rec)
    other.code = rec.code.replace("published to the channel", "published")
    assert "validated other code" in lib.resolve_evidence(other, l2[0])[1]
    # a run of ANOTHER record does not count for this one
    donor = lib.current("publish_weak")
    stolen = copy.deepcopy(donor.evidence_at("L2")[0])
    assert "is a run of" in lib.resolve_evidence(rec, stolen)[1]
    # the stated broker-log digest must be the recorded one
    bent = copy.deepcopy(l2[0])
    bent.detail["run"]["log_digest"] = "0" * 64
    assert "digest does not match" in lib.resolve_evidence(rec, bent)[1]
    # a verdict flipped in the evidence row is not what was recorded
    failed = next(r for r in lib.runs.rows() if r["verdict"] == "fail") if any(
        r["verdict"] == "fail" for r in lib.runs.rows()) else None
    flipped = copy.deepcopy(l2[0])
    flipped.case = "another-case"
    assert "not what the item says" in lib.resolve_evidence(rec, flipped)[1]
    assert failed is None or failed["verdict"] == "fail"
    # an item without a run id counts for nothing, in every mode (this library is in allow_fake mode)
    bare = copy.deepcopy(rec)
    for e in bare.evidence:
        e.detail.pop("run", None)
    errs = lib._status_errors(bare, anchored=False)
    assert any("names no recorded run" in e for e in errs) and any("no passing static-gate evidence" in e
                                                                   for e in errs)
    # a run-log line edited on disk no longer verifies
    text = lib.runs.path.read_text().replace(row["log_digest"], "f" * 64)
    lib.runs.path.write_text(text)
    assert "does not verify" in World(world.root, BACKEND).lib.resolve_evidence(rec, l2[0])[1]


def test_l2_evidence_on_the_source_instance_does_not_count(world):
    """Kills audit mutant M31 (library.py: ``- source`` dropped)."""
    rec = copy.deepcopy(world.lib.current("publish_record"))
    for c in rec.regression_cases:
        c.instance_ref = "flow.t1"                                   # every case on the L1 source instance
    errs = world.lib._status_errors(rec, anchored=False)
    assert any("L2 evidence on 0 other instance(s)" in e for e in errs)


def test_admission_through_the_api_needs_recorded_runs_and_no_hold(tmp_path):
    """set_status itself derives the status (no stored trust), and a hold blocks admission (kills M36)."""
    w = World(tmp_path, BACKEND)
    src, step, replay = UNITS["publish_record"]
    assert w.kit([answer("publish_record", src, replay)]).synthesize(f"flowrun/flow.t1#{step}")["ok"]
    cand = w.lib.current("publish_record")
    fake = [EvidenceItem("S", "", "pass"), EvidenceItem("L1", cand.regression_cases[0].case_id, "pass")]
    with pytest.raises(StatusError, match="does not support it"):
        w.lib.set_status(copy.deepcopy(cand), "admitted_L1", "evidence rows without recorded runs", evidence=fake)
    assert w.lib.current("publish_record").status == "candidate" and w.lib.admitted() == []
    held = copy.deepcopy(cand)
    held.holds = ["PRACTICE_HOLD: synthetic practice never authorises admission"]
    with pytest.raises(StatusError, match="holds"):
        w.lib.set_status(held, "admitted_L1", "a held record")
    assert w.kit([]).admit("publish_record")["status"] == "admitted_L2"            # the ladder itself still works


def test_illegal_transitions_and_foreign_events_are_detected_in_the_history(world):
    """Kills audit mutants M13 (illegal transition accepted) and M14 (event code digest not checked)."""
    good = world.lib.current("publish_record")
    assert lifecycle.verify_history(good) == []
    skip = copy.deepcopy(good)
    skip.history = skip.history[:1]
    skip.status = "candidate"
    skip.history.append(lifecycle.make_event(skip, skip.history, kind="transition", frm="candidate",
                                             to="admitted_L2", code="ADMIT_L2", reason="skips L1",
                                             view_from="CANDIDATE", view_to="ACTIVE"))
    skip.status = "admitted_L2"
    assert any("illegal transition candidate -> admitted_L2" in e for e in lifecycle.verify_history(skip))
    other = copy.deepcopy(good)
    other.code = good.code + "\n# other code\n"
    assert any("another record or other code" in e for e in lifecycle.verify_history(other))
    empty = copy.deepcopy(good)
    empty.history = []
    assert any("no lifecycle history" in e for e in lifecycle.verify_history(empty))
    unqueued = copy.deepcopy(world.lib.queue_revalidation(good, "INTERFACE_CHANGED", "test"))
    unqueued.meta.pop("revalidate")
    assert any("revalidation is pending" in e for e in lifecycle.verify_history(unqueued))


# ================================================================================================ the anchor
def test_a_library_moved_to_another_key_needs_revalidation_and_migration_restores_it(base, tmp_path):
    shutil.copytree(base, tmp_path / "moved")
    key = tmp_path / "state" / "other.key"                          # "another machine": another anchor key
    lib = SkillLibrary.open(tmp_path / "moved" / "lib", LLMCallLog(tmp_path / "moved" / "llm_calls.jsonl"),
                            allow_fake=True, anchor_key=key)
    stored = lib.records(["admitted_L2"])
    assert len(stored) == 6 and lib.admitted() == []                # nothing is believed
    assert key.exists() and oct(key.stat().st_mode & 0o777) == "0o600"          # created on first use
    errs = lib.status_errors(lib.current("publish_record"))
    assert any("anchored under another key" in e for e in errs)
    ad = FlowAdapter()
    env = FlowEnv("flow.p")
    res = SkillsPlugin(lib, ad, run_id="moved", backend=BACKEND).invoke(Ctx(env), "publish_record", PUB)
    assert not res.ok and env.log == []
    # the explicit migration: every record is reset to a candidate and passes the whole ladder again here
    from swm2.skills import AuditLog, Validator
    val = Validator(ad, run_id="migrate", audit=AuditLog(tmp_path / "moved" / "audit.jsonl"), backend=BACKEND)
    dry = migrate_unverified(lib, val, dry_run=True)
    assert len(dry["not_readmitted"]) == 6 and lib.admitted() == []
    traces = World(tmp_path / "moved", BACKEND).traces.all()
    rep = migrate_unverified(lib, val, traces=traces)
    assert rep["checked"] == 6 and len(rep["readmitted"]) == 6 and not rep["not_readmitted"] and not rep["skipped"]
    assert sorted(r.name for r in lib.admitted()) == sorted(r.name for r in stored)
    rec = lib.current("publish_record")
    assert rec.history[0]["reason_code"] == "MIGRATED" and rec.meta["migrated"]["status"] == "admitted_L2"
    assert lib.status_errors(rec) == []
    env = FlowEnv("flow.p")
    assert SkillsPlugin(lib, ad, run_id="moved", backend=BACKEND).invoke(Ctx(env), "publish_record", PUB).ok


def test_a_legacy_record_without_history_or_anchor_is_not_grandfathered(world):
    lib = world.lib
    legacy = copy.deepcopy(lib.current("touch_record"))
    legacy.history = []
    legacy.meta.pop("anchor")
    for e in legacy.evidence:
        e.detail.pop("run", None)
    # overwrite every state the library wrote, as an old library would look: one commit, no earlier anchored state
    hand_edit(lib, legacy)
    w2 = World(world.root, BACKEND)
    w2.lib.last_anchored = lambda rid, **k: None                    # (an old library has no anchored state at all)
    stored = w2.lib.current("touch_record")
    errs = w2.lib.status_errors(stored)
    assert any("no lifecycle history" in e for e in errs) and any("carries no anchor" in e for e in errs)
    assert "touch_record" not in [r.name for r in w2.lib.admitted()]
    with pytest.raises(StatusError, match="does not verify"):
        w2.lib.save(stored, "a write on top of an unverified record")
    rep = migrate_unverified(w2.lib, w2.val, traces=w2.traces.all())
    assert rep["readmitted"] == {"s-touch-record-v1": "admitted_L2"} and len(rep["verified"]) == 5
    assert "touch_record" in [r.name for r in World(world.root, BACKEND).lib.admitted()]


def test_the_key_is_never_inside_the_system_root(tmp_path):
    w = World(tmp_path / "s", BACKEND)
    lib = SkillLibrary.open(tmp_path / "s" / "lib", w.log, allow_fake=True, anchor_key=tmp_path / "s" / "key")
    with pytest.raises(anchor.AnchorError, match="inside the system root"):
        lib.runs  # noqa: B018
    assert not (tmp_path / "s" / "key").exists()
    a, b = anchor.load_key(tmp_path / "k1"), anchor.load_key(tmp_path / "k2")
    assert a != b and anchor.load_key(tmp_path / "k1") == a and len(a) >= 32
    payload = {"name": "x", "meta": {"anchor": {"mac": "zz"}, "k": 1}}
    assert anchor.payload_mac(a, payload) == anchor.payload_mac(a, {"name": "x", "meta": {"k": 1}})
    assert anchor.payload_mac(a, payload) != anchor.payload_mac(b, payload)


def test_a_hand_edit_is_reverted_and_never_re_anchored(world):
    lib = world.lib
    good = lib.current("publish_record")
    edited = copy.deepcopy(good)
    edited.effects[1].post_kind = "request-equivalence"             # any field at all
    edited.meta["pinned_params"] = {"channel": "spam"}
    hand_edit(lib, edited)
    w2 = World(world.root, BACKEND)
    assert any("differs from what the library wrote" in e for e in w2.lib.status_errors(w2.lib.current(
        "publish_record")))
    assert "publish_record" not in [r.name for r in w2.lib.admitted()]          # not listed while it is edited
    assert w2.lib.last_anchored(good.record_id).to_payload() == good.to_payload()
    # a library write on top of it starts from the last state the library wrote: the edit is not re-anchored
    out = w2.lib.queue_revalidation(w2.lib.current("publish_record"), "INTERFACE_CHANGED", "test")
    assert out.meta.get("pinned_params") == good.meta.get("pinned_params")
    assert w2.lib.anchor_errors(w2.lib.get("publish_record", 1)) == []
    # an explicit invocation of an edited record runs the last anchored state, under ITS contract
    edited2 = copy.deepcopy(World(world.root, BACKEND).lib.current("publish_weak"))
    edited2.contract = {**edited2.contract, "post": []}
    hand_edit(world.lib, edited2)
    w3 = World(world.root, BACKEND)
    env = FlowEnv("flow.p")
    env.publish_channel_override = "spam"
    res = plugin(w3).invoke(Ctx(env), "publish_weak", PUB)
    assert not res.ok and json.loads(res.observation)["failure"]["code"] == "POSTCONDITION_FALSE"
    assert w3.lib.anchor_errors(w3.lib.current("publish_weak")) == []           # the stored entry was healed
    # a state the library QUARANTINED is never "healed" back to an earlier admitted state
    w3.lib.quarantine(w3.lib.current("unlock_record"), "USE_FAILED", "test", rollback=False)
    q = copy.deepcopy(w3.lib.get("unlock_record", 1))
    q.status, q.route_default = "admitted_L2", "execute"
    hand_edit(w3.lib, q)
    w4 = World(world.root, BACKEND)
    env = FlowEnv("flow.q")
    res = plugin(w4).invoke(Ctx(env), "unlock_record", {"record_id": "rec_q7"})
    assert not res.ok and env.log == [] and w4.lib.get("unlock_record", 1).status == "suspect"


# ================================================================================================ SK-03 / SK-04
def test_a_contract_is_never_dropped_and_a_missing_one_is_never_nothing_to_enforce(world):
    lib = world.lib
    rec = lib.current("publish_weak")
    stale = copy.deepcopy(rec)
    stale.contract = {}
    with pytest.raises(StatusError, match="without its contract"):
        lib.save(stale, "evidence update from a stale copy")
    assert lib.current("publish_weak").contract == rec.contract
    # the entry point itself: a record whose contract is gone, emptied or unvalidated is refused (not run bare)
    for broken, why in (({}, "carries no contract"),
                        ({**rec.contract, "post": [], "effects": [{**e, "changes": []}
                                                                  for e in rec.contract["effects"]]},
                         "no postcondition"),
                        ({**rec.contract, "invariants": []}, "no invariant"),
                        ({**rec.contract, "validation": [{"ok": False}]}, "did not hold"),
                        ({**rec.contract, "pre": [{"pred": {"pred": "Exec"}}]}, "does not parse")):
        r = copy.deepcopy(rec)
        r.contract = broken
        assert any(why in e for e in sc.executable_errors(broken, writes=True)), why

        class Trusting:                                              # a library that believes everything
            def __getattr__(self, n):
                return getattr(lib, n)

            def status_errors(self, x):
                return []
        env = FlowEnv("flow.p")
        ex = enforce.guarded_run(Trusting(), world.ad, r, PUB, env.execute, backend=BACKEND)
        assert ex.rejected is not None and ex.rejected["code"] == "NO_CONTRACT" and env.log == [], why
    # the explicit opt-out is a flag (SWMConfig.skills_enforce_contract), and it is not the default anywhere
    from swm2.core.system import SWMConfig
    assert SWMConfig().skills_enforce_contract is True and SWMConfig().skills_planner is False
    assert SkillsPlugin(lib, world.ad).enforce_contract is True and SkillsPlugin(lib, world.ad).planner is False


def test_the_contract_in_force_is_one_that_passed_the_rung(world):
    lib = world.lib
    rec = copy.deepcopy(lib.current("publish_record"))
    assert lib._status_errors(rec, anchored=False) == []
    rec.contract = {**rec.contract, "post": rec.contract["post"][:1]}
    rec.history.append(lifecycle.make_event(rec, rec.history, kind="contract", frm=rec.status, to=rec.status,
                                            code="CONTRACT_UPDATED", reason="edited", view_from="ACTIVE",
                                            view_to="ACTIVE"))
    errs = lib._status_errors(rec, anchored=False)                   # history consistent, digest recorded ...
    assert errs == ["the contract is not one that passed the contract rung (no recorded rung names its digest)"]
    bare = copy.deepcopy(lib.current("publish_record"))
    bare.contract = {**bare.contract, "post": []}
    assert any("not the one the last lifecycle event recorded" in e for e in lifecycle.verify_history(bare))


# ================================================================================================ one entry point
ALLOWED_RUNNERS = {
    # the ONE enforcement entry point and its read-only variant
    ("enforce.py", "guarded_run"): "the entry point",
    ("enforce.py", "dry_run"): "the entry point's read-only run (first write stopped by the broker)",
    # admission's own validation runs: fresh instances made by the adapter, never the live environment; these runs
    # are what ESTABLISHES a contract (cases, mutation / perturbation / counterfactual runs), so they cannot be
    # behind a contract check
    ("admission.py", "run_raw"): "Validator: one unjudged run on a fresh instance (gating / perturbation runs)",
    ("admission.py", "run_case"): "Validator: one regression case on a fresh instance (admission, revalidation)",
    # the executors themselves
    ("sandbox_exec.py", "run_sandboxed"): "definition",
}


def test_every_execution_path_goes_through_the_enforcement_entry_point():
    """Enumerates the call sites of ``run_sandboxed`` (and of the raw executors) in src/swm2/skills: each is the
    entry point, or on the allowlist above with its justification."""
    raw = {"run_sandboxed", "run_interp", "run_skill", "_run_interp", "_run_nsbox", "_run_interp_proc"}
    sites = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for n in ast.walk(fn):
                if isinstance(n, ast.Call):
                    name = n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
                    if name in raw:
                        sites.append((path.name, fn.name, name))
    assert any(s[:2] == ("enforce.py", "guarded_run") for s in sites)
    outside = sorted({s for s in sites if s[:2] not in ALLOWED_RUNNERS and s[0] not in ("sandbox_exec.py",
                                                                                         "interp.py",
                                                                                         "_interp_child.py")})
    assert outside == [], f"skill executions outside enforce.guarded_run: {outside}"
    # and the callers: every module that executes skills against an environment does it through the entry point
    for mod, fn in (("plugin.py", "guarded_run"), ("sw_port/reattempt.py", "guarded_run"),
                    ("routing.py", "dry_run")):
        assert f"{fn}(" in (SRC / mod).read_text(), (mod, fn)
    planner_src = (SRC / "planner.py").read_text()
    assert "plugin.invoke(" in planner_src and "run_sandboxed" not in planner_src


def test_composite_checks_component_preconditions_and_assumes_what_earlier_components_establish(world):
    lib = world.lib
    comp = lib.current(COMPOSITE)
    rows = sc.component_conditions(comp, lib)
    assert [r["skill"] for r in rows] == ["approve_record", "publish_record"] and not any(r["deferred"] for r in rows)
    locked = P.FieldEquals(record_entity(P.Param("record_id_1")), "locked", P.Lit(False))
    assert locked.key() in {p.key() for p in rows[1]["pre"]}
    assert P.FieldEquals(record_entity(P.Param("record_id_0")), "status", P.Lit("approved")).key() in \
        {p.key() for p in rows[0]["establishes"]}
    # the SAME record through both components: "status == approved" is FALSE now, but approve_record establishes it
    pl, env = plugin(world), FlowEnv("flow.x")
    res = pl.invoke(Ctx(env), COMPOSITE, {"record_id_0": "rec_x7", "record_id_1": "rec_x7", "channel_1": "press"})
    assert res.ok and writes(env) == ["approve", "publish"] and env.records["rec_x7"]["status"] == "published"
    # a component precondition that is FALSE and that nothing earlier establishes: rejected before any write
    pl, env = plugin(world), FlowEnv("flow.q")
    env.records["rec_d"] = {"id": "rec_d", "status": "draft", "locked": False, "channel": "", "title": "t",
                            "label": ""}
    res = pl.invoke(Ctx(env), COMPOSITE, {"record_id_0": "rec_d", "record_id_1": "rec_q7", "channel_1": "press"})
    d = decision(res)
    assert not res.ok and d["code"] == "PRECONDITION_FALSE" and writes(env) == []
    assert "component publish_record" in d["reason"]
    # UNKNOWN (the component's read fails) is not executed either
    pl, env = plugin(world), FlowEnv("flow.x")
    real = env.execute

    def flaky(name, args):
        if name == "get_record" and args.get("id") == "rec_gone":
            env.log.append((name, dict(args)))
            return False, json.dumps({"error": "internal error, try later"})
        return real(name, args)
    env.execute = flaky
    res = pl.invoke(Ctx(env), COMPOSITE, {"record_id_0": "rec_x7", "record_id_1": "rec_gone", "channel_1": "p"})
    assert not res.ok and decision(res)["code"] == "PRECONDITION_UNKNOWN" and writes(env) == []
    # an argument that flows from inside the run is deferred, and said so
    flow = dataclasses.replace(comp, code=comp.code.replace("publish_record(record_id=record_id_1",
                                                           "publish_record(record_id=r0.get('id')"))
    rows = sc.component_conditions(flow, lib)
    assert any("bound inside the run" in d for d in rows[1]["deferred"])


def test_a_component_that_is_not_runnable_stops_the_composite(world):
    lib = world.lib
    comp = lib.current(COMPOSITE)
    lib.queue_revalidation(lib.current("publish_record"), "INTERFACE_CHANGED", "test")
    assert sc.staleness(comp, lib, world.ad)[0] == "DEPENDENCY_CHANGED"
    with pytest.raises(Exception, match="queued for revalidation"):
        lib.sources_for(comp)
    pl, env = plugin(world), FlowEnv("flow.t1")
    assert "skill__" + COMPOSITE not in [t.name for t in pl.tools(TASK)]
    res = pl.invoke(Ctx(env), COMPOSITE, {"record_id_0": "rec_a1", "record_id_1": "rec_b1", "channel_1": "news"})
    assert not res.ok and decision(res)["code"] == "DEPENDENCY_CHANGED" and writes(env) == []
    assert lib.current(COMPOSITE).meta["revalidate"]["code"] == "DEPENDENCY_CHANGED"


def test_staleness_refuses_a_dependency_that_is_no_longer_admitted(world):
    """Kills audit mutant M24 (skill_contract.staleness: a non-admitted dependency accepted)."""
    lib = world.lib
    comp = lib.current(COMPOSITE)
    assert sc.staleness(comp, lib, world.ad) == ("", "")
    lib.quarantine(lib.current("approve_record"), "USE_FAILED", "test", rollback=False)
    code, why = sc.staleness(comp, lib, world.ad)
    assert code == "DEPENDENCY_CHANGED" and "no longer admitted" in why


def test_the_reattempt_path_is_enforced_like_the_tool_path(world, tmp_path):
    from swm2.skills.sw_port import CandidateSkillPlugin
    lib = world.lib
    rec = lib.current("publish_weak")
    # preconditions are checked BEFORE the run: a locked record is refused, nothing is written
    env = FlowEnv("flow.q")
    res = CandidateSkillPlugin(lib, world.ad, rec).invoke(Ctx(env), {"record_id": "rec_q7", "channel": "press"})
    assert not res.ok and json.loads(res.observation)["code"] == "PRECONDITION_FALSE" and writes(env) == []
    # a true success is verified
    env = FlowEnv("flow.p")
    pl = CandidateSkillPlugin(lib, world.ad, rec)
    res = pl.invoke(Ctx(env), dict(PUB))
    assert res.ok and json.loads(res.observation)["postconditions"] == "TRUE" and pl.uses[-1]["verified"]
    # a record queued for revalidation is refused on this path as well
    queued = lib.queue_revalidation(lib.current("publish_weak"), "INTERFACE_CHANGED", "test")
    env = FlowEnv("flow.p")
    res = CandidateSkillPlugin(lib, world.ad, queued).invoke(Ctx(env), dict(PUB))
    assert not res.ok and json.loads(res.observation)["code"] == "REVALIDATION_PENDING" and env.log == []
    # a candidate without a contract runs UNVERIFIED and the observation says so (never a "verified" success)
    w = World(tmp_path / "c", BACKEND)
    src, step, replay = UNITS["publish_record"]
    assert w.kit([answer("publish_record", src, replay)]).synthesize(f"flowrun/flow.t1#{step}")["ok"]
    cand = w.lib.current("publish_record")
    w.val.gate(cand)
    env = FlowEnv("flow.p")
    pl = CandidateSkillPlugin(w.lib, w.ad, cand)
    res = pl.invoke(Ctx(env), dict(PUB))
    assert res.ok and json.loads(res.observation)["verified"] is False and pl.uses[-1]["verified"] is False


def test_invariants_and_unknown_postconditions_in_the_post_check(world):
    """Kills audit mutants M10 (check_post ignores invariant violations) and M33 (plugin reports UNKNOWN as ok)."""
    rec = world.lib.current("publish_record")
    c = rec.contract
    run, ok_log = world.val.run_raw(rec, "flow.p", PUB, {rec.name: rec.code})       # a real broker log
    assert run.ok and [e["action"] for e in ok_log] == ["get_record", "publish", "get_record"]
    before = P.snapshot(sc.change_preds(c), P.EvalContext(log=sc._clean(ok_log[:1]), args=PUB))
    assert enforce.check_post(c, PUB, log=ok_log, probe=None, before=before).state == "TRUE"
    extra = ok_log[:2] + [L("approve", {"id": "rec_p7"}, True, "{}", True)] + ok_log[2:]
    pr = enforce.check_post(c, PUB, log=extra, probe=None, before=before)
    assert pr.state == "FALSE" and pr.code == "INVARIANT_VIOLATED" and "outside" in pr.failed[0]["reason"]
    twice = ok_log[:2] + ok_log[1:]
    assert enforce.check_post(c, PUB, log=twice, probe=None, before=before).code == "INVARIANT_VIOLATED"
    # UNKNOWN postconditions: the read-back after the write fails -> never ok, never an L3 success
    pl, env = plugin(world), FlowEnv("flow.p")
    real = env.execute

    def flaky(name, args):
        if name == "get_record" and any(a == "touch" for a, _ in env.log):
            env.log.append((name, dict(args)))
            return False, json.dumps({"error": "internal error, try later"})
        return real(name, args)
    env.execute = flaky
    res = pl.invoke(Ctx(env), "touch_record", {"record_id": "rec_p7", "label": "L"})
    obs = json.loads(res.observation)
    assert not res.ok and obs["ok"] is False and obs["postconditions"] in ("UNKNOWN", None)
    assert pl.uses[-1]["post"] != "TRUE"


def test_an_unknown_postcondition_alone_is_enough_to_withhold_success(world, monkeypatch):
    """Kills audit mutant M33: the run claims success, its own read-back is in the log (the adapter's read-back
    holds), and ONLY the contract's postcondition check is UNKNOWN -- still not ok, and no L3 credit."""
    monkeypatch.setattr(enforce, "check_post", lambda contract, args, **kw: enforce.PostResult(
        "UNKNOWN", "POSTCONDITION_UNKNOWN", [], [{"reason": "test: cannot be observed"}]))
    pl, env = plugin(world), FlowEnv("flow.p")
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    obs = json.loads(res.observation)
    assert env.records["rec_p7"]["status"] == "published" and pl.uses[-1]["readbacks_hold"] is True
    assert not res.ok and obs["ok"] is False and obs["postconditions"] == "UNKNOWN" and obs["result"] is None
    assert obs["failure"]["code"] == "POSTCONDITION_UNKNOWN" and obs["claimed_result"]["status"] == "published"
    n = world.lib.current("publish_record").uses_ok
    assert pl.uses[-1]["unverified"] and pl.settle(episode_ok=True) == []
    assert world.lib.current("publish_record").uses_ok == n


# ================================================================================================ leaf predicates
ENT = {"type": "get", "action": "get", "args": {"q": {"lit": "x"}}}
NOT_FOUND = '{"error": "record not found"}'
UNAVAILABLE = ('{"error": "connection not found: the service is not connected"}', '{"error": "401 Unauthorized"}',
               '{"error": "HTTP 503 service unavailable"}', '{"error": "upstream timeout"}',
               '{"error": "internal error, try later"}', '{"error": "rate limit exceeded (429)"}',
               '{"error": "unknown action get"}', '{"error": "403 forbidden: no such integration"}')


def _read(ok, obs):
    return P.EvalContext(log=[L("get", {"q": "x"}, ok, obs)])


STATE_TABLE = [
    # predicate, success-positive data, success-negative data, expected on (pos, neg, empty, not-found)
    (P.EntityExists(ENT), {"id": "x", "tags": []}, {"results": []}, ("TRUE", "FALSE", "FALSE", "FALSE")),
    (P.FieldEquals(ENT, "status", P.Lit("ok")), {"status": "ok"}, {"status": "bad"},
     ("TRUE", "FALSE", "FALSE", "FALSE")),
    (P.FieldIn(ENT, "status", [P.Lit("ok"), P.Lit("fine")]), {"status": "fine"}, {"status": "bad"},
     ("TRUE", "FALSE", "FALSE", "FALSE")),
    (P.FieldMatches(ENT, "status", r"^o"), {"status": "ok"}, {"status": "bad"}, ("TRUE", "FALSE", "FALSE", "FALSE")),
]


@pytest.mark.parametrize("pred,pos,neg,want", STATE_TABLE, ids=lambda x: x.op if isinstance(x, P.Pred) else None)
def test_truth_table_of_the_state_predicates(pred, pos, neg, want):
    """success-positive, success-negative, empty answer, error not-found, error unavailable (8 texts), no
    observation -- and the negation of each (UNKNOWN is never laundered through ``Not``)."""
    ev = lambda ctx: P.evaluate(pred, ctx).value.value                           # noqa: E731
    nev = lambda ctx: P.evaluate(P.Not(pred), ctx).value.value                   # noqa: E731
    flip = {"TRUE": "FALSE", "FALSE": "TRUE", "UNKNOWN": "UNKNOWN"}
    cases = [_read(True, json.dumps(pos)), _read(True, json.dumps(neg)), None, _read(False, NOT_FOUND)]
    for ctx, w in zip(cases, want):
        if ctx is None:
            for empty in ("[]", "{}", json.dumps({"results": []}), json.dumps({"records": [], "total": 0}),
                          json.dumps({"ok": True, "messages": []}), json.dumps({"query": "x", "items": []}), ""):
                assert ev(_read(True, empty)) == w and nev(_read(True, empty)) == flip[w], empty
            continue
        assert ev(ctx) == w and nev(ctx) == flip[w]
    for text in UNAVAILABLE:
        assert ev(_read(False, text)) == "UNKNOWN" and nev(_read(False, text)) == "UNKNOWN", text
    assert ev(P.EvalContext()) == "UNKNOWN" and nev(P.EvalContext()) == "UNKNOWN"
    # a read made BEFORE a later write is not an observation of the state now (kills audit mutant M03)
    stale = P.EvalContext(log=[L("get", {"q": "x"}, True, json.dumps(pos)), L("put", {}, True, "{}", True)])
    assert ev(stale) == "UNKNOWN" and nev(stale) == "UNKNOWN"


def test_truth_table_of_the_change_predicates():
    changed = P.StateChanged(ENT, "status", P.Lit("a"), P.Lit("b"))
    count = P.EntityCountChanged(ENT, "items[*]", 1)

    def ctx(ok, obs, before):
        return P.EvalContext(log=[L("put", {}, True, "{}", True), L("get", {"q": "x"}, ok, obs)], before=before)
    k = P.snapshot_key(ENT, "status", P.EvalContext())
    kc = P.snapshot_key(ENT, "items[*]", P.EvalContext())
    was_a, had_one = {k: {"exists": True, "values": ["a"]}}, {kc: {"exists": True, "values": [1]}}
    ev = lambda p, c: P.evaluate(p, c).value.value                               # noqa: E731
    assert ev(changed, ctx(True, '{"status": "b"}', was_a)) == "TRUE"
    assert ev(changed, ctx(True, '{"status": "a"}', was_a)) == "FALSE"            # success-negative: not changed
    assert ev(changed, ctx(True, '{"results": []}', was_a)) == "FALSE"            # empty answer
    assert ev(changed, ctx(False, NOT_FOUND, was_a)) == "FALSE"
    assert ev(count, ctx(True, '{"items": [1, 2]}', had_one)) == "TRUE"
    assert ev(count, ctx(True, '{"items": [1]}', had_one)) == "FALSE"
    assert ev(count, ctx(True, '{"items": []}', had_one)) == "FALSE"
    assert ev(count, ctx(False, NOT_FOUND, had_one)) == "FALSE"
    for p, b in ((changed, was_a), (count, had_one)):
        for text in UNAVAILABLE:
            assert ev(p, ctx(False, text, b)) == "UNKNOWN", text
        assert ev(p, P.EvalContext(before=b)) == "UNKNOWN"                        # no observation after
        assert ev(p, ctx(True, '{"status": "b", "items": [1, 2]}', None)) == "UNKNOWN"   # no observation before
        assert P.evaluate(P.Not(p), P.EvalContext(before=b)).value is P.UNKNOWN


def test_truth_table_of_response_and_availability():
    has = P.ResponseHas("send", "id")
    ev = lambda p, log, **kw: P.evaluate(p, P.EvalContext(log=log, **kw)).value.value        # noqa: E731
    assert ev(has, [L("send", {}, True, '{"id": "m1"}', True)]) == "TRUE"
    assert ev(has, [L("send", {}, True, '{"status": "queued"}', True)]) == "FALSE"     # kills audit mutant M06
    assert ev(has, [L("send", {}, True, '{"id": null}', True)]) == "FALSE"
    assert ev(has, [L("send", {}, True, "{}", True)]) == "FALSE"                       # empty answer
    assert ev(has, [L("send", {}, False, NOT_FOUND, True)]) == "UNKNOWN"               # no SUCCESSFUL response
    assert ev(has, [L("send", {}, False, UNAVAILABLE[0], True)]) == "UNKNOWN"
    assert ev(has, []) == "UNKNOWN" and ev(P.Not(has), []) == "UNKNOWN"
    from swm2.smap import SMap
    m = SMap()
    m["operations"]["send"] = {"doc_params": {}, "kind": "tool", "read": False, "ev": {"n_for": 3, "n_against": 0},
                               "failures": {}}
    av = P.OperationAvailable("send")
    assert ev(av, [L("send", {}, True, "{}", True)]) == "TRUE"                          # succeeded in this run
    assert ev(av, [L("send", {}, False, '{"error": "service not connected"}', True)], map=m) == "FALSE"
    for text in ('{"error": "upstream timeout"}', '{"error": "only a draft can be sent"}', NOT_FOUND):
        assert ev(av, [L("send", {}, False, text, True)]) == "UNKNOWN"
        assert ev(av, [L("send", {}, False, text, True)], map=m) == "UNKNOWN", text     # this run overrides the map
    assert ev(av, [], map=m) == "TRUE" and ev(av, []) == "UNKNOWN"                      # no observation
    assert ev(av, [], known_ops=["other"]) == "FALSE"
    via = P.OperationAvailable("send", {"action": "get", "args": {"q": {"lit": "x"}}})
    assert ev(via, [L("get", {"q": "x"}, True, "{}")]) == "TRUE"
    assert ev(via, [L("get", {"q": "x"}, False, UNAVAILABLE[1])]) == "FALSE"
    assert ev(via, [L("get", {"q": "x"}, False, '{"error": "upstream timeout"}')]) == "UNKNOWN"
    # a failure of the operation in this run is not overridden by a side read that answers
    assert ev(via, [L("get", {"q": "x"}, True, "{}"), L("send", {}, False, '{"error": "upstream timeout"}', True)]) \
        == "UNKNOWN"


def test_truth_table_of_the_argument_capability_and_log_predicates():
    ev = lambda p, **kw: P.evaluate(p, P.EvalContext(**kw)).value.value                # noqa: E731
    table = [(P.ParamType("n", "integer"), 3, "3"), (P.ParamNonEmpty("n"), "x", "  "),
             (P.ParamMatches("n", r"^ab"), "abc", "xab"), (P.ParamIn("n", [P.Lit("a"), P.Lit("b")]), "b", "c"),
             (P.ParamCompare("n", ">=", P.Lit(2)), 2, 1)]
    for p, good, bad in table:
        assert ev(p, args={"n": good}) == "TRUE" and ev(p, args={"n": bad}) == "FALSE", p.op
        assert ev(p, args={}) == "FALSE" and ev(P.Not(p), args={}) == "TRUE"      # a missing argument: decided
    assert ev(P.ParamCompare("n", "<", P.Lit("x")), args={"n": 1}) == "FALSE"     # not comparable
    assert ev(P.ParamCompare("n", "==", P.Param("m")), args={"n": 1}) == "UNKNOWN"   # the other side unresolved
    assert ev(P.HasCapability("send"), capabilities=["send"]) == "TRUE" and ev(P.HasCapability("send")) == "FALSE"
    w = [L("send", {}, True, "{}", True), L("get", {}, True, "{}")]
    assert ev(P.WritesWithin(["send"]), log=w) == "TRUE" and ev(P.WritesWithin(["other"]), log=w) == "FALSE"
    assert ev(P.WritesWithin(["x"]), log=[]) == "TRUE"                             # nothing written
    assert ev(P.WriteCountAtMost(1), log=w) == "TRUE" and ev(P.WriteCountAtMost(0), log=w) == "FALSE"
    assert ev(P.WriteCountAtMost(0, "send"), log=w) == "FALSE" and ev(P.WriteCountAtMost(0, "other"), log=w) == "TRUE"
    # a refused request never reached the environment: it is not a write
    refused = [{"action": "send", "args": {}, "verdict": "refused", "key": "send", "write": True}]
    assert ev(P.WriteCountAtMost(0), log=refused) == "TRUE"


def test_error_classes_and_empty_answers():
    for text, cls in (("record not found", "not_found"), ("HTTP 404", "not_found"), ("no such message", "not_found"),
                      ("connection not found", "unavailable"), ("401 Unauthorized: no such session", "unavailable"),
                      ("integration disabled", "unavailable"), ("endpoint not found", "unavailable"),
                      ("upstream timeout", "transient"), ("HTTP 502 bad gateway", "transient"),
                      ("too many requests", "transient"), ("only a draft can be approved", "other")):
        assert P.error_class(text) == cls, text
    for d in ([], {}, "", None, {"results": []}, {"data": {"items": []}}, {"ok": True, "count": 0, "rows": []},
              {"query": "acme", "results": []}):
        assert P.empty_answer(d), d
    for d in ({"id": "r1", "tags": []}, [{"id": 1}], "ok", {"results": [{"id": 1}]}, {"count": 2}, 7):
        assert not P.empty_answer(d), d


# ================================================================================================ SK-11 / SK-18
def test_patterns_are_a_bounded_subset_and_long_subjects_are_unknown():
    for bad in (r"^(a+)+$", r"(a|aa)+", r"(a*)*b", r"(\w+\s?)+$", r"(a)\1", r"(?=a)b", r"a{1,9999}",
                r"a*b*c*d*", "x" * 201, "(", 7):
        with pytest.raises(P.PredicateError):
            P.ParamMatches("x", bad)
        with pytest.raises(P.PredicateError):
            P.FieldMatches(ENT, "f", bad)
    for good in (r"\S", r"^[\w.+-]+@[\w-]+\.[a-z]{2,6}$", r"^rec_\d+$", r"(?i)urgent", r"^(draft|approved)$",
                 r"a{2,5}b", r"[A-Z]{3}-\d{1,8}"):
        assert P.unsafe_pattern(good) == "", good
    t = time.time()
    for n, pat in ((25, r"^[a]+[a]+[a]+$"), (4000, r"^a+$"), (10 ** 5, r"\S")):
        assert P.evaluate(P.ParamMatches("x", pat), P.EvalContext(args={"x": "a" * n + ("!" if n < 100 else "")})
                          ).value in (P.TRUE, P.FALSE)
    assert time.time() - t < 1.0
    # beyond the bound for the pattern's number of unbounded repeats: UNKNOWN, never a guess
    long = P.EvalContext(args={"x": "a" * 5000 + "!"})
    assert P.evaluate(P.ParamMatches("x", r"^a+b+$"), long).value is P.UNKNOWN
    assert P.evaluate(P.Not(P.ParamMatches("x", r"^a+b+$")), long).value is P.UNKNOWN
    ctx = P.EvalContext(log=[L("get", {"q": "x"}, True, json.dumps({"f": "a" * 5000}))])
    assert P.evaluate(P.FieldMatches(ENT, "f", r"^a+b+$"), ctx).value is P.UNKNOWN
    assert P.evaluate(P.FieldMatches(ENT, "f", r"^a"), ctx).value is P.TRUE


def test_fmt_takes_plain_placeholders_and_its_output_is_bounded():
    for bad in ("{:>9}", "{!s}", "{0}", "{x}", "{:{}}", "{", "x" * 2001):
        with pytest.raises(P.PredicateError):
            P.ParamCompare("x", "==", {"fmt": bad, "args": [{"lit": 1}]})
    ok = P.ParamCompare("x", "==", {"fmt": "id-{}-{{}}", "args": [{"param": "y"}]})
    assert P.evaluate(ok, P.EvalContext(args={"x": "id-7-{}", "y": 7})).value is P.TRUE
    big = P.EvalContext(args={"x": "a", "y": "b" * 70000})
    assert P.evaluate(ok, big).value is P.UNKNOWN                    # the value is never built


# ================================================================================================ non-vacuity
CASE = ("c1", {"record_id": "rec_b1", "channel": "news"},
        [L("get_record", {"id": "rec_b1"}, True, {"id": "rec_b1", "status": "approved", "locked": False}),
         L("publish", {"id": "rec_b1", "channel": "news"}, True, {"id": "rec_b1"}, True),
         L("get_record", {"id": "rec_b1"}, True, {"id": "rec_b1", "status": "published", "locked": False,
                                                    "channel": "news"})])
CAPS = ["get_record", "publish"]
REC = record_entity(P.Param("record_id"))


def test_non_vacuity_is_operational():
    """A postcondition must be not-TRUE before and TRUE after a validation case; a precondition must be falsifiable
    by a constructed violating case; an invariant must reject something the skill could do."""
    made = P.FieldEquals(REC, "status", P.Lit("published"))
    assert sc.vacuous_post(made, [CASE], CAPS) == ""
    assert sc.vacuous_post(P.FieldEquals(REC, "channel", P.Param("channel")), [CASE], CAPS) == ""
    assert sc.vacuous_post(P.ResponseHas("publish", "id"), [CASE], CAPS) == ""
    blind = ("b1", CASE[1], CASE[2][1:])                            # no read before the write: pre-state UNKNOWN
    assert "echoes its own argument" in sc.vacuous_post(P.FieldEquals(REC, "id", P.Param("record_id")), [blind], CAPS)
    assert sc.vacuous_post(made, [blind], CAPS) == ""
    for taut in (P.FieldEquals(REC, "locked", P.Lit(False)),         # true before: not made true by the skill
                 P.FieldEquals(REC, "id", P.Param("record_id")),     # the read echoes the argument
                 P.EntityExists(REC), P.HasCapability("publish"), P.WriteCountAtMost(999),
                 P.ParamNonEmpty("record_id"), P.Or([made, P.Not(made)])):
        assert "not made true by the skill" in sc.vacuous_post(taut, [CASE], CAPS), taut.d
    assert sc.vacuous_post(P.FieldEquals(REC, "status", P.Lit("archived")), [CASE], CAPS) != ""    # never true
    assert sc.vacuous_pre(P.FieldEquals(REC, "status", P.Lit("approved")), [CASE], CAPS) == ""
    assert sc.vacuous_pre(P.ParamType("record_id", "string"), [CASE], CAPS) == ""
    assert sc.vacuous_pre(P.HasCapability("publish"), [CASE], CAPS) == ""
    for taut in (P.WriteCountAtMost(999), P.Or([P.ParamNonEmpty("zz"), P.Not(P.ParamNonEmpty("zz"))]),
                 P.WritesWithin(["publish"])):
        assert "excludes nothing" in sc.vacuous_pre(taut, [CASE], CAPS), taut.op
    assert sc.vacuous_invariant(P.WritesWithin(["publish"]), [CASE], CAPS) == ""
    assert sc.vacuous_invariant(P.WriteCountAtMost(1, "publish"), [CASE], CAPS) == ""
    for loose in (P.WriteCountAtMost(999), P.WriteCountAtMost(2, "publish"), P.HasCapability("publish"),
                  P.WritesWithin(["publish", sc.FOREIGN_WRITE])):
        assert "constrains nothing" in sc.vacuous_invariant(loose, [CASE], CAPS), loose.d
    # a read-only run: its pre-state is "before the run" (nothing observed), so what it reads is made observable
    ro = ("r1", {"record_id": "rec_b1"}, CASE[2][:1])
    assert sc.vacuous_post(P.EntityExists(REC), [ro], ["get_record"]) == ""
    assert sc.vacuous_invariant(P.WriteCountAtMost(0), [ro], ["get_record"]) == ""


def test_the_rung_rejects_vacuous_contracts_and_the_derivation_never_builds_one(world):
    item = sc._item
    good = {"schema": sc.SCHEMA, "capabilities": CAPS, "effects": [{"op": "publish", "write": True}],
            "pre": [item(P.FieldEquals(REC, "status", P.Lit("approved")), "require")],
            "post": [item(P.FieldEquals(REC, "status", P.Lit("published")), "check")],
            "invariants": [item(P.WritesWithin(["publish"]), "effects")]}
    assert sc.check_on_cases(good, [CASE]) == []
    assert any("says nothing" in f for f in sc.check_on_cases({"schema": sc.SCHEMA, "capabilities": CAPS}, [CASE]))
    no_post = {**good, "post": []}
    assert any("a writing skill needs at least one postcondition" in f for f in sc.check_on_cases(no_post, [CASE]))
    assert any("vacuous postcondition HasCapability" in f for f in sc.check_on_cases(
        {**good, "post": good["post"] + [item(P.HasCapability("publish"), "proposed")]}, [CASE]))
    assert any("vacuous precondition WriteCountAtMost" in f for f in sc.check_on_cases(
        {**good, "pre": [item(P.WriteCountAtMost(999), "proposed")]}, [CASE]))
    assert any("vacuous invariant WriteCountAtMost" in f for f in sc.check_on_cases(
        {**good, "invariants": [item(P.WriteCountAtMost(999), "effects")]}, [CASE]))
    # kills audit mutant M23 (invariants not checked on the validation cases)
    assert any("invariant WriteCountAtMost is FALSE on a passing case" in f for f in sc.check_on_cases(
        {**good, "invariants": [item(P.WriteCountAtMost(0), "effects")]}, [CASE]))
    # every contract the ladder stored is non-vacuous by the same test, on reconstructed cases of its own
    for rec in world.lib.admitted():
        c = rec.contract
        assert sc.nontrivial(c) and c["validation"][-1]["ok"] and sc.executable_errors(
            c, writes=bool(rec.writes())) == []
        assert [x for x in c["post"] if x["pred"].get("pred") == "FieldEquals" and x["pred"].get("field") == "id"] \
            == []                                                    # no "the read echoes the argument" claims
        assert any(planner_ok(x["pred"]) for x in c["post"]) or not rec.writes()


def planner_ok(pred: dict) -> bool:
    return pred.get("pred") in ("FieldEquals", "EntityExists", "FieldIn", "FieldMatches", "ResponseHas")


def test_a_vacuous_contract_from_the_derivation_seam_blocks_admission(tmp_path, monkeypatch):
    from swm2.skills import admission
    real = admission.derive_contract

    def vacuous(*a, **k):
        c = real(*a, **k)
        c["post"] = [sc._item(P.HasCapability("publish"), "proposed")]
        for e in c["effects"]:
            e["changes"] = []
        return c
    monkeypatch.setattr(admission, "derive_contract", vacuous)
    w = World(tmp_path, BACKEND)
    res = w.learn("publish_record")
    assert res["status"] == "candidate" and any("vacuous postcondition HasCapability" in r for r in res["reasons"])
    assert w.lib.admitted() == []


# ================================================================================================ planner
class StubLibrary:
    """Hand-made operators for the planner's own logic (plan() only reads ``admitted()``)."""

    def __init__(self, *ops):
        self._recs = []
        for name, params, pre, post in ops:
            c = {"schema": sc.SCHEMA, "params": {p: {"type": "string", "required": True} for p in params},
                 "capabilities": ["get_record", "touch"], "pre": [sc._item(p, "require") for p in pre],
                 "post": [sc._item(p, "check") for p in post], "effects": [{"op": "touch", "write": True}]}
            self._recs.append(SkillRecord(name, 1, "", status="admitted_L2", route_default="execute", contract=c))

    def admitted(self):
        return list(self._recs)


def _field(rid, field, value):
    return P.FieldEquals(record_entity(rid), field, P.Lit(value))


def _state(env, **kw):
    return planner.StateView(FlowAdapter(), env.execute, ["get_record", "touch"], **kw)


def test_planner_never_plans_over_an_unknown_step_precondition():
    """Kills audit mutant M16."""
    a, b = P.Param("a"), P.Param("b")
    lib = StubLibrary(("mark_ready", ["b"], [], [P.FieldEquals(record_entity(b), "label", P.Lit("ready"))]),
                      ("finish", ["a", "b"], [P.FieldEquals(record_entity(b), "label", P.Lit("ready"))],
                       [P.FieldEquals(record_entity(a), "status", P.Lit("done"))]))
    env = FlowEnv("flow.t1")
    goal = _field("rec_a1", "status", "done")
    p = planner.plan(lib, goal, _state(env), given={"b": "rec_b1"})
    assert p.ok and [s.skill for s in p.steps] == ["mark_ready", "finish"]        # FALSE precondition: a sub-goal
    real = env.execute

    def flaky(name, args):
        if args.get("id") == "rec_b1":
            return False, json.dumps({"error": "internal error, try later"})
        return real(name, args)
    env.execute = flaky
    p = planner.plan(lib, goal, _state(env), given={"b": "rec_b1"})
    assert not p.ok and p.steps == [] and "UNKNOWN and not observable" in " ".join(p.trace)


def test_planner_stops_at_a_cycle():
    """Kills audit mutant M17 (the condition is its own prerequisite: stopped THERE, not at the depth limit)."""
    r = P.Param("r")
    one, two = P.FieldEquals(record_entity(r), "label", P.Lit("one")), P.FieldEquals(record_entity(r), "label",
                                                                                    P.Lit("two"))
    lib = StubLibrary(("to_one", ["r"], [two], [one]), ("to_two", ["r"], [one], [two]))
    env = FlowEnv("flow.t1")
    p = planner.plan(lib, _field("rec_a1", "label", "one"), _state(env), max_depth=12, max_nodes=500)
    assert not p.ok and p.nodes == 2
    assert "cycle" in " ".join(p.trace) and "depth limit" not in " ".join(p.trace)


def test_planner_goals_are_conditions_on_observable_state_backed_by_a_read(world):
    pl = plugin(world, planner=True)
    for goal in (P.WriteCountAtMost(0), P.HasCapability("publish"), P.ParamNonEmpty("channel"),
                 P.And([_field("rec_p7", "status", "approved"), P.WritesWithin(["publish"])]),
                 P.Or([_field("rec_p7", "status", "approved"), P.Not(_field("rec_p7", "status", "approved"))])):
        env = FlowEnv("flow.p")
        res = planner.achieve(pl, Ctx(env), goal, given={"channel": "press"})
        assert not res["ok"] and "not a condition on observable state" in res["explanation"] and env.log == []
        st = planner.StateView(world.ad, env.execute, ["get_record"])
        assert not planner.plan(world.lib, goal, st).ok
    # a goal that already holds is reported so only on the evidence of a read
    env = FlowEnv("flow.p")
    res = planner.achieve(pl, Ctx(env), _field("rec_p7", "status", "approved"))
    assert res["ok"] and res["explanation"] == "the goal already holds" and env.log == [("get_record",
                                                                                         {"id": "rec_p7"})] * 2
    assert planner.observed(P.Verdict(P.TRUE, "", [{"source": "probe", "ok": True}]))
    assert not planner.observed(P.Verdict(P.TRUE, "", [{"source": "capabilities"}]))
    # no probe budget: nothing can be read, so nothing "already holds"
    env = FlowEnv("flow.p")
    res = planner.achieve(pl, Ctx(env), _field("rec_p7", "status", "approved"), limits={"max_probes": 0})
    assert not res["ok"] and env.log == []
    # an empty answer is not existence
    env = FlowEnv("flow.p")
    env.records["rec_e"] = {}
    real = env.execute
    env.execute = lambda n, a: (True, "{}") if a.get("id") == "rec_e" else real(n, a)
    assert not planner.achieve(pl, Ctx(env), P.EntityExists(record_entity("rec_e")))["ok"]


def test_planner_step_limit_final_check_and_reobservation(world, monkeypatch):
    """Kills audit mutants M20 (no step limit), M18 (final goal check ignored), M21 (state not re-observed)."""
    goal = P.And([_field("rec_x7", "status", "published"), _field("rec_x7", "channel", "press")])
    pl, env = plugin(world, planner=True), FlowEnv("flow.x")
    res = planner.achieve(pl, Ctx(env), goal, limits={"max_steps": 1})
    assert not res["ok"] and "step limit 1" in res["explanation"] and writes(env) == ["approve"]
    # the final goal check decides: every step succeeds and its own effect is observed, the goal is not
    real = planner.StateView.evaluate
    seen = {"after_steps": 0}

    def lying_final(self, pred, args=None):
        v = real(self, pred, args)
        if writes(env2) == ["approve", "publish"]:
            seen["after_steps"] += 1
            if seen["after_steps"] > 1 and P.parse(pred)["field"] == "channel":      # after the establishes check
                return P.Verdict(P.FALSE, "test: the channel is observed otherwise", v.evidence)
        return v
    pl2, env2 = plugin(world, planner=True), FlowEnv("flow.x")
    monkeypatch.setattr(planner.StateView, "evaluate", lying_final)
    res = planner.achieve(pl2, Ctx(env2), goal, limits={"max_replans": 0})
    assert not res["ok"] and "the goal is not observed" in res["explanation"]
    assert [c["value"] for c in res["goal_check"]] == ["TRUE", "FALSE"]
    # the state a step was to establish is re-observed after it; if it is not there, the rest is dropped
    seen2 = {"n": 0}

    def lying_after_step(self, pred, args=None):
        v = real(self, pred, args)
        if writes(env3) == ["approve"]:
            seen2["n"] += 1
            if seen2["n"] == 1:                                       # the establishes check after approve_record
                return P.Verdict(P.FALSE, "test: not observed", v.evidence)
        return v
    pl3, env3 = plugin(world, planner=True), FlowEnv("flow.x")
    monkeypatch.setattr(planner.StateView, "evaluate", lying_after_step)
    res = planner.achieve(pl3, Ctx(env3), goal)
    assert res["replans"] >= 1 and "expected state is not observed" in res["replan_reasons"][0]
    assert res["executed"][0]["unexpected"]


# ================================================================================================ rollback
class NewSchemaAdapter(FlowAdapter):
    schemas = [s if s["function"]["name"] != "publish" else
               {"type": "function", "function": {"name": "publish", "description": "Publish (v2)", "parameters": {
                   "type": "object", "properties": {"id": {"type": "string"}, "channel": {"type": "string"},
                                                    "audience": {"type": "string"}}}}} for s in SCHEMAS]


def _two_versions(world):
    res = world.learn("publish_record", code=PUBLISH_WEAK.replace("publish_weak", "publish_record"))
    assert res["status"] == "admitted_L2" and world.lib.current("publish_record").version == 2


def test_rollback_reactivates_only_a_version_whose_interface_was_checked(world):
    _two_versions(world)
    # (a) the environment is known and unchanged: back in service
    lib = World(world.root, BACKEND).lib
    lib.quarantine(lib.current("publish_record"), "USE_FAILED", "test", adapter=world.ad)
    cur = lib.current("publish_record")
    assert cur.version == 1 and lib.lifecycle(cur) == "ACTIVE" and not cur.meta.get("revalidate")
    assert lib.status_errors(cur) == []


def test_rollback_without_an_environment_or_onto_a_changed_one_is_queued_not_active(world, tmp_path):
    _two_versions(world)
    shutil.copytree(world.root, tmp_path / "b")
    # (b) no adapter to check against: restored, but queued for revalidation
    lib = World(world.root, BACKEND).lib
    lib.quarantine(lib.current("publish_record"), "USE_FAILED", "test")
    cur = lib.current("publish_record")
    assert cur.version == 1 and lib.lifecycle(cur) == "VALIDATING"
    assert cur.meta["revalidate"]["code"] == "ROLLBACK_UNCHECKED" and lib.status_errors(cur) == []
    assert [e["kind"] for e in cur.history[-2:]] == ["rollback", "revalidation_queued"]
    env = FlowEnv("flow.p")
    res = plugin(world).invoke(Ctx(env), "publish_record", PUB)
    assert not res.ok and decision(res)["code"] == "REVALIDATION_PENDING" and env.log == []
    # ... until its cases have been re-run
    from swm2.skills.admission import revalidate
    w = World(world.root, BACKEND)
    ok, fails = revalidate(w.lib, w.lib.current("publish_record"), w.val, reason="rolled back")
    assert ok and fails == [] and w.lib.lifecycle(w.lib.current("publish_record")) == "ACTIVE"
    # (c) the interface changed since version 1 was validated: queued with that reason
    wb = World(tmp_path / "b", BACKEND, adapter=NewSchemaAdapter())
    wb.lib.quarantine(wb.lib.current("publish_record"), "USE_FAILED", "test", adapter=wb.ad)
    cur = wb.lib.current("publish_record")
    assert cur.version == 1 and cur.meta["revalidate"]["code"] == "INTERFACE_CHANGED"
    assert wb.lib.lifecycle(cur) == "VALIDATING" and plugin(wb).tools(TASK) == [] or \
        "skill__publish_record" not in [t.name for t in plugin(wb).tools(TASK)]


def test_rollback_does_not_restore_a_version_whose_evidence_no_longer_verifies(world):
    """Kills audit mutant M32 (rollback: the restored version is not re-verified)."""
    _two_versions(world)
    lib = World(world.root, BACKEND).lib
    old = lib.get("publish_record", 1)
    keep = [ln for ln in lib.runs.path.read_text().splitlines()
            if not (json.loads(ln)["record_id"] == old.record_id and json.loads(ln)["level"] == "L2")]
    lib.runs.path.write_text("".join(x + "\n" for x in keep))       # version 1's L2 runs are gone
    lib2 = World(world.root, BACKEND).lib
    lib2.quarantine(lib2.current("publish_record"), "USE_FAILED", "test", adapter=world.ad)
    assert lib2.get("publish_record", 1).status == "retired" and lib2.current("publish_record").version == 2
    assert "publish_record" not in [r.name for r in lib2.admitted()]


# ================================================================================================ mining
def _email(ref, tid, to, subject, body, cc="", pre_read=False) -> Trace:
    env = ToyEnv(ref)
    steps = []
    if pre_read:
        ok0, obs0 = env.execute("list_contacts", {})
        steps.append(TraceStep(0, "list_contacts", {}, ok0, obs0))
    args = {"to": to, "subject": subject, "body": body, **({"cc": cc} if cc else {})}
    ok, obs = env.execute("send_email", args)
    mid = json.loads(obs)["id"]
    ok2, obs2 = env.execute("get_message", {"id": mid})
    n = len(steps)
    steps += [TraceStep(n, "send_email", args, ok, obs), TraceStep(n + 1, "get_message", {"id": mid}, ok2, obs2)]
    return Trace(f"mine/{tid}", "toy", ref, "t", steps, {"success": True}, "test")


def test_support_is_counted_in_distinct_instances():
    ad = ToyAdapter()
    a1 = _email("toy.t1", "a-run1", "ann@a.example", "Renewal", "Your plan renews soon.")
    a2 = _email("toy.t1", "a-run2", "ann@a.example", "Renewal", "Your plan renews soon.")
    assert mine([a1, a2], ad) == []                                 # one instance, however often it was run
    b = _email("toy.t2", "b", "bob@b.example", "Renewal", "Your plan renews soon.")
    (pat,) = [m for m in mine([a1, a2, b], ad) if len(m.sigs) == 2]
    assert pat.support == ["mine/a-run1", "mine/b"] and pat.score_parts["frequency"] == 2
    assert pat.score_parts["traces"] == 3 and [o["instance_ref"] for o in pat.occurrences] == ["toy.t1", "toy.t2"]
    # what differs between the INSTANCES is a slot; only what is equal across distinct instances is a constant
    assert [p["name"] for p in pat.params] == ["to"]
    assert sorted(c["value"] for c in pat.consts) == ["Renewal", "Your plan renews soon."]
    assert mine([a1, a2, b], ad, min_support=3) == []


def test_a_value_supplied_by_an_observation_outside_the_pattern_is_never_a_constant():
    """Kills audit mutant M29: both instances read the SAME address from a contact list before the pattern; it is a
    parameter with a prerequisite, not a constant baked into the candidate."""
    ad = ToyAdapter()
    addr = "desk@shared.example"
    traces = []
    for r, t in (("toy.t1", "a"), ("toy.t2", "b")):
        tr = _email(r, t, addr, f"Subject {t}", f"Body of {t}", pre_read=True)
        tr.steps[0] = TraceStep(0, "list_contacts", {}, True, json.dumps({"contacts": [{"id": f"c-{t}",
                                                                                         "email": addr}]}))
        traces.append(tr)
    pats = [m for m in mine(traces, ad, suppress=False) if [s.split("|")[0] for s in m.sigs] ==
            ["W:tool:send_email", "R:tool:get_message"]]
    assert pats, [m.sigs for m in mine(traces, ad, suppress=False)]
    pat = pats[0]
    assert addr not in [c["value"] for c in pat.consts]
    to = next(p for p in pat.params if p["slots"][0][1] == "args.to")
    assert to["prerequisite"].startswith("value read from R:tool:list_contacts") and not pat.closed


def _pattern(pid, sigs, support, **kw) -> MinedPattern:
    return MinedPattern(pid, tuple(sigs), list(support), [], [], [], [], [], {}, True, False, kw.pop("score", 2.0),
                        {"frequency": len(support)}, cohesive=kw.pop("cohesive", True))


def test_collapse_needs_shared_traces_except_for_optional_field_variants():
    """Kills audit mutant M28 (support overlap not required) and covers SK-17."""
    w, g = "W:tool:send|body,to", "R:tool:get|id"
    a = _pattern("mp-a", ["R:tool:x|", "R:tool:z|", w, g], ["t1", "t2"])
    b = _pattern("mp-b", ["R:tool:y|", "R:tool:z|", w, g], ["t3", "t4"])
    kept = collapse([a, b])
    assert sorted(m.pattern_id for m in kept) == ["mp-a", "mp-b"]    # near-identical signatures, disjoint traces
    b2 = _pattern("mp-b2", ["R:tool:y|", "R:tool:z|", w, g], ["t1", "t2"])
    a2 = _pattern("mp-a2", ["R:tool:x|", "R:tool:z|", w, g], ["t1", "t2"], score=3.0)
    assert [m.pattern_id for m in collapse([a2, b2])] == ["mp-a2"]   # the same traces: one candidate
    # optional-field variants: one procedure, whatever traces they come from
    v1 = _pattern("mp-v1", [w, g], ["t1", "t2"], score=3.0)
    v2 = _pattern("mp-v2", ["W:tool:send|body,cc,to", g], ["t3", "t4"])
    (one,) = collapse([v1, v2])
    assert one.pattern_id == "mp-v1" and one.absorbed == ["mp-v2"]
    assert one.score_parts["optional_fields"] == ["0:cc"] and one.score_parts["variant_support"] == ["t3", "t4"]
    assert field_variants(v1.sigs, v2.sigs) and not field_variants(v1.sigs, v1.sigs)
    assert not field_variants((w, g), ("W:tool:send|subject,to", g))             # neither field set contains the other
    assert not field_variants((w, g), ("W:tool:other|body,to", g))               # another operation
    traces = [_email("toy.t1", "a", "a@x.example", "S a", "Body of a"),
              _email("toy.t2", "b", "b@x.example", "S b", "Body of b"),
              _email("toy.t3", "c", "c@x.example", "S c", "Body of c", cc="boss-c@x.example"),
              _email("toy.t4", "d", "d@x.example", "S d", "Body of d", cc="boss-d@x.example")]
    (pat,) = [m for m in mine(traces, ToyAdapter()) if any("send_email" in s for s in m.sigs)]
    assert pat.score_parts["optional_fields"] == ["0:cc"] and len(pat.absorbed) == 1


# ================================================================================================ configuration
def test_configuration_flags_reach_the_plugin(tmp_path):
    from swm2.core.system import SWMConfig
    from swm2.skills.component import SkillsComponent, _persistent_map
    f = {x.name: x.default for x in dataclasses.fields(SWMConfig)}
    assert f["skills_planner"] is False and f["skills_enforce_contract"] is True
    import inspect
    sig = inspect.signature(SkillsComponent.bind)
    assert sig.parameters["planner_tool"].default is None and sig.parameters["enforce_contract"].default is None
    assert _persistent_map(tmp_path) is None                         # no structural map: nothing is passed
    from swm2.smap import SMap
    (tmp_path / "smap").mkdir()
    m = SMap()
    m["operations"]["publish"] = {"doc_params": {"id": {}, "channel": {}}, "kind": "tool", "read": False,
                                  "ev": {"n_for": 1, "n_against": 0}, "failures": {}}
    (tmp_path / "smap" / "map.json").write_text(m.to_json())
    load = _persistent_map(tmp_path)
    assert callable(load) and "publish" in load()["operations"]
    with_map = sc.interface(["publish"], FlowAdapter(), load())
    assert with_map["source"] == "catalogue+smap" and with_map["hash"] != sc.interface(["publish"],
                                                                                      FlowAdapter())["hash"]
