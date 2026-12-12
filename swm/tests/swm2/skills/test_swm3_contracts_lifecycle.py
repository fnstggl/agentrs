"""SWM3: lifecycle records, status integrity, quarantine / rollback, interface and dependency revalidation, and
persistence across a restart. MECHANICS ONLY (scripted fake model, the record-workflow toy, backend ``interp``)."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from swm.agent import Task
from swm2.skills import SkillLibrary, lifecycle
from swm2.skills import predicates as P
from swm2.skills import skill_contract as sc
from swm2.skills.admission import revalidate
from swm2.skills.component import SkillsComponent
from swm2.skills.fakes import TemplateSkillWriter
from swm2.skills.learner_tools import SkillsKit
from swm2.skills.plugin import SkillsPlugin
from swm2.skills.record import ADMITTED, STATUSES, StatusError, SkillRecord

from swm2_skills_toy import FakeLLM
from swm3_flow_toy import (PUBLISH_WEAK, SCHEMAS, UNITS, Ctx, FlowAdapter, FlowEnv, World, answer, record_entity)

BACKEND = "interp"
ALL = ("approve_record", "publish_record", "unlock_record", "publish_weak", "touch_record")
PUB = {"record_id": "rec_p7", "channel": "press"}
TASK = Task(id="flow.p", instruction="Publish record rec_p7 to channel press.")


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("swm3_lifecycle_base")
    w = World(root, BACKEND)
    w.learn_all(ALL)
    before = {r.name: {"digest": r.full_digest, "status": r.status, "history": r.history, "contract": r.contract}
              for r in w.lib.admitted()}
    return root, before


@pytest.fixture()
def world(base, tmp_path):
    shutil.copytree(base[0], tmp_path / "w")
    return World(tmp_path / "w", BACKEND)


def plugin(w, **kw):
    return SkillsPlugin(w.lib, w.ad, run_id="swm3_test", backend=BACKEND, **kw)


def decision(res) -> dict:
    return json.loads(res.observation.split("\nDECISION: ", 1)[1])


def hand_edit(lib: SkillLibrary, rec: SkillRecord) -> None:
    """Write a record's entry straight into the repository -- NOT through propose / set_status / save."""
    with lib.repo.transaction("hand edit", author="someone") as tx:
        tx.put(lib._entry(rec))


# ================================================================================================ lifecycle events
def test_every_transition_appends_a_machine_readable_event(world):
    rec = world.lib.current("publish_record")
    assert [(e["kind"], e["from"], e["to"], e["reason_code"], e["view_from"], e["view_to"]) for e in rec.history] == [
        ("transition", None, "candidate", "PROPOSED", "DISCOVERED", "CANDIDATE"),
        ("transition", "candidate", "admitted_L1", "ADMIT_L1", "CANDIDATE", "ADMITTED"),
        ("transition", "admitted_L1", "admitted_L2", "ADMIT_L2", "ADMITTED", "ACTIVE")]
    for ev in rec.history:
        assert set(ev) >= {"from", "to", "reason_code", "reason", "evidence_refs", "backend", "contract_version",
                           "ts", "record_id", "prev", "h"}
        assert ev["reason"].strip() and ev["reason_code"] in lifecycle.REASON_CODES and ev["ts"] > 0
        for ref in ev["evidence_refs"]:                              # every evidence ref resolves in the record
            rid, i = ref[len("ev:"):].rsplit(":", 1)
            assert rid == rec.record_id and 0 <= int(i) < len(rec.evidence)
    l1, l2 = rec.history[1], rec.history[2]
    assert l1["backend"] == BACKEND and l1["contract_version"] >= 1 and l2["contract_version"] >= l1["contract_version"]
    levels = lambda ev: {rec.evidence[int(r.rsplit(":", 1)[1])].level for r in ev["evidence_refs"]}  # noqa: E731
    assert {"S", "L1", "C"} <= levels(l1) and {"L2", "C"} <= levels(l2)
    assert lifecycle.verify_history(rec) == [] and world.lib.status_errors(rec) == []
    assert all(v in lifecycle.VIEW_STATES for ev in rec.history for v in (ev["view_from"], ev["view_to"]))


def test_no_transition_without_a_reason(world):
    rec = world.lib.current("publish_record")
    n = len(rec.history)
    for blank in ("", "   ", None):
        with pytest.raises(StatusError, match="needs a reason"):
            world.lib.set_status(world.lib.current("publish_record"), "suspect", blank)
    with pytest.raises(ValueError):
        lifecycle.make_event(rec, rec.history, kind="transition", frm="admitted_L2", to="suspect", code="USE_FAILED",
                             reason=" ", view_from="ACTIVE", view_to="QUARANTINED")
    with pytest.raises(ValueError):
        lifecycle.make_event(rec, rec.history, kind="transition", frm="admitted_L2", to="suspect", code="",
                             reason="because", view_from="ACTIVE", view_to="QUARANTINED")
    cur = world.lib.current("publish_record")
    assert cur.status == "admitted_L2" and len(cur.history) == n                    # nothing happened
    # every way the status can change goes through an event: the stored transitions are exactly the history
    done = world.lib.set_status(cur, "suspect", "test: taken out of service", code="QUARANTINED")
    assert done.history[-1]["reason"] == "test: taken out of service" and len(done.history) == n + 1
    assert done.history[-1]["to"] == done.status == "suspect" and lifecycle.verify_history(done) == []
    # ``save`` cannot change the status, and cannot drop or rewrite an event
    stale = copy.deepcopy(done)
    stale.history = stale.history[:1]
    assert world.lib.save(stale, "test: evidence only").history == done.history
    stale.status = "admitted_L2"
    with pytest.raises(StatusError):
        world.lib.save(stale, "test: status by save")


def test_view_mapping_covers_every_stored_status(world):
    rec = world.lib.current("publish_record")
    views = {}
    for status in STATUSES:
        r = copy.deepcopy(rec)
        r.status = status
        r.route_default = {"admitted_L2": "execute", "trusted": "execute", "admitted_L1": "advise"}.get(status, "skip")
        views[status] = lifecycle.view_state(r)
    assert views == {"candidate": "VALIDATING", "admitted_L1": "ADMITTED", "admitted_L2": "ACTIVE",
                     "trusted": "ACTIVE", "suspect": "QUARANTINED", "retired": "REJECTED"}
    r = copy.deepcopy(rec)
    r.status, r.evidence, r.gate = "candidate", [], {}
    assert lifecycle.view_state(r) == "CANDIDATE"
    r.gate = {"passed": False}
    assert lifecycle.view_state(r) == "REJECTED"
    r = copy.deepcopy(rec)
    r.status, r.meta = "retired", {**r.meta, "status_reason": "superseded by s-publish-record-v2"}
    assert lifecycle.view_state(r) == "SUPERSEDED"
    r = copy.deepcopy(rec)
    r.meta = {**r.meta, "revalidate": {"code": "INTERFACE_CHANGED", "reason": "x"}}
    assert lifecycle.view_state(r) == "VALIDATING"                  # admitted, but queued: not auto-executed
    r = copy.deepcopy(rec)
    r.route_default = "advise"
    assert lifecycle.view_state(r) == "ADMITTED"


# ================================================================================================ status integrity
def test_status_cannot_be_set_by_editing_the_field(tmp_path):
    w = World(tmp_path, BACKEND)
    src, step, replay = UNITS["publish_record"]
    out = w.kit([answer("publish_record", src, replay)]).synthesize(f"flowrun/flow.t1#{step}")
    cand = w.lib.current(out["name"])
    assert cand.status == "candidate" and w.lib.admitted() == []
    # (1) the bare field edit: status and route written into the stored entry
    forged = copy.deepcopy(cand)
    forged.status, forged.route_default = "admitted_L2", "execute"
    hand_edit(w.lib, forged)
    stored = w.lib.get("publish_record", 1)
    assert stored.status == "admitted_L2"                           # the field really is edited on disk ...
    errs = w.lib.status_errors(stored)
    assert any("changed outside the library API" in e for e in errs)            # ... and is not believed
    assert any("no passing L1 case" in e for e in errs) and any("L2 evidence on 0" in e for e in errs)
    assert w.lib.admitted() == []
    pl = plugin(w)
    assert pl.tools(TASK) == [] and pl.brief(TASK) == ""
    env = FlowEnv("flow.p")
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    assert not res.ok and decision(res)["code"] == "STATUS_NOT_VERIFIED" and env.log == []
    # (2) with a history forged to match (a correct hash chain): the evidence still does not support the level
    forged2 = copy.deepcopy(cand)
    for to, code in (("admitted_L1", "ADMIT_L1"), ("admitted_L2", "ADMIT_L2")):
        forged2.history.append(lifecycle.make_event(forged2, forged2.history, kind="transition", frm=forged2.status,
                                                    to=to, code=code, reason="forged", view_from="CANDIDATE",
                                                    view_to="ACTIVE"))
        forged2.status = to
    forged2.route_default = "execute"
    hand_edit(w.lib, forged2)
    stored = w.lib.get("publish_record", 1)
    assert lifecycle.verify_history(stored) == []                   # the forged chain is internally consistent
    errs = w.lib.status_errors(stored)
    assert any("no passing L1 case" in e for e in errs) and any("L2 evidence on 0" in e for e in errs)
    assert w.lib.admitted() == [] and plugin(w).tools(TASK) == []
    # (3) a rewritten event breaks the chain; a dropped event leaves the status unexplained
    hand_edit(w.lib, cand)                                           # back to the genuine candidate
    res = w.kit([]).admit("publish_record")
    assert res["status"] == "admitted_L2"
    good = w.lib.current("publish_record")
    assert w.lib.status_errors(good) == [] and [r.name for r in w.lib.admitted()] == ["publish_record"]
    edited = copy.deepcopy(good)
    edited.history[1]["reason_code"] = "ROLLBACK"
    assert any("not intact" in e for e in lifecycle.verify_history(edited))
    dropped = copy.deepcopy(good)
    dropped.history = dropped.history[:-1]
    assert any("changed outside the library API" in e for e in lifecycle.verify_history(dropped))
    promoted = copy.deepcopy(good)
    promoted.status, promoted.uses_ok = "trusted", 3                 # the counters edited too
    hand_edit(w.lib, promoted)
    assert w.lib.admitted() == [] and any("fewer than 3 recorded successful uses" in e
                                          for e in w.lib.status_errors(w.lib.get("publish_record", 1)))


# ================================================================================================ quarantine, rollback
def test_failed_new_version_is_quarantined_and_the_previous_version_rolled_back(world):
    lib = world.lib
    v1 = lib.current("publish_record")
    # version 2 (a weaker body under the same name) is validated and admitted: it supersedes version 1
    res = world.learn("publish_record", code=PUBLISH_WEAK.replace("publish_weak", "publish_record"))
    assert res["status"] == "admitted_L2", res
    v2 = lib.current("publish_record")
    old = lib.get("publish_record", 1)
    assert v2.version == 2 and old.status == "retired" and lib.lifecycle(old) == "SUPERSEDED"
    assert old.history[-1]["reason_code"] == "SUPERSEDED" and old.meta["superseded"] == {"by": v2.record_id,
                                                                                         "was": "admitted_L2"}
    # version 2 claims a success that the read-back refutes -> quarantined; version 1 is back in service
    pl, env = plugin(world), FlowEnv("flow.p")
    env.publish_channel_override = "spam"
    assert not pl.invoke(Ctx(env), "publish_record", PUB).ok
    (bad,) = pl.settle(episode_ok=True)
    assert bad.version == 2 and bad.status == "suspect" and bad.meta["quarantine"]["code"] == "POSTCONDITION_FAILED"
    assert lib.lifecycle(lib.get("publish_record", 2)) == "QUARANTINED"
    cur = lib.current("publish_record")
    assert cur.version == 1 and cur.status == "admitted_L2" and cur.code == v1.code and lib.lifecycle(cur) == "ACTIVE"
    ev = cur.history[-1]
    assert (ev["kind"], ev["from"], ev["to"], ev["reason_code"], ev["view_from"], ev["view_to"]) == \
        ("rollback", "retired", "admitted_L2", "ROLLBACK", "SUPERSEDED", "ACTIVE")
    assert cur.meta["rolled_back_from"] == bad.record_id and lib.status_errors(cur) == []
    assert [r.record_id for r in lib.admitted() if r.name == "publish_record"] == [v1.record_id]
    # the restored version runs (and, being the stricter body, refuses the same bad write instead of claiming it)
    pl2, env2 = plugin(world), FlowEnv("flow.p")
    assert pl2.invoke(Ctx(env2), "publish_record", PUB).ok and env2.records["rec_p7"]["channel"] == "press"
    # nothing is restored while a version is in service, and only a superseded version ever is
    assert lib.rollback("publish_record", "again") is None
    assert lib.rollback("unlock_record", "nothing was superseded") is None
    lib.quarantine(lib.current("unlock_record"), "USE_FAILED", "test: no previous version")
    assert lib.current("unlock_record").status == "suspect" and lib.rollback("unlock_record", "none") is None


# ================================================================================================ interface change
class NewSchemaAdapter(FlowAdapter):
    """The publish operation's documented schema changed (a new field); the environment behaves as before."""
    schemas = [s if s["function"]["name"] != "publish" else
               {"type": "function", "function": {"name": "publish", "description": "Publish (v2)", "parameters": {
                   "type": "object", "properties": {"id": {"type": "string"}, "channel": {"type": "string"},
                                                    "audience": {"type": "string"}}}}} for s in SCHEMAS]


class BrokenPublishEnv(FlowEnv):
    def execute(self, name, args):
        if name == "publish" and "audience" not in args:
            self.log.append((name, dict(args)))
            return False, json.dumps({"error": "audience is required"})
        return super().execute(name, args)


class BrokenPublishAdapter(NewSchemaAdapter):
    """... and here it also behaves differently: publish now needs the new field."""

    def make(self, ref):
        env, task = super().make(ref)
        return BrokenPublishEnv(ref), task


def test_interface_change_is_not_executed_and_is_revalidated(base, tmp_path):
    shutil.copytree(base[0], tmp_path / "w")
    w = World(tmp_path / "w", BACKEND, adapter=NewSchemaAdapter())
    lib = w.lib
    rec = lib.current("publish_record")
    old_hash = rec.contract["interface"]["hash"]
    assert sc.interface(rec.contract["capabilities"], w.ad)["hash"] != old_hash
    assert sc.staleness(rec, lib, w.ad)[0] == "INTERFACE_CHANGED" and sc.staleness(rec, lib, FlowAdapter()) == ("", "")
    pl, env = plugin(w), FlowEnv("flow.p")
    assert "skill__publish_record" in [t.name for t in pl.tools(TASK)]
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    d = decision(res)
    assert not res.ok and d["code"] == "INTERFACE_CHANGED" and d["executed"] is False and env.log == []
    rec = lib.current("publish_record")
    assert rec.status == "admitted_L2" and rec.meta["revalidate"]["code"] == "INTERFACE_CHANGED"
    assert lib.lifecycle(rec) == "VALIDATING" and rec.history[-1]["kind"] == "revalidation_queued"
    assert [r.record_id for r in lib.pending_revalidation()] == [rec.record_id]
    assert "skill__publish_record" not in [t.name for t in pl.tools(TASK)]           # queued: not offered
    assert decision(pl.invoke(Ctx(env), "publish_record", PUB))["code"] == "REVALIDATION_PENDING" and env.log == []
    # untouched skills (their operations did not change) still run
    assert sc.staleness(lib.current("unlock_record"), lib, w.ad) == ("", "")
    # revalidation re-runs its L1 / L2 cases under the new interface; they pass -> back in service, hash updated
    n_ev = len(rec.evidence)
    ok, fails = revalidate(lib, rec, w.val, reason="schema of publish changed")
    rec = lib.current("publish_record")
    assert ok and fails == [] and "revalidate" not in rec.meta and lib.lifecycle(rec) == "ACTIVE"
    assert len(rec.evidence) >= n_ev + len(rec.regression_cases)
    assert rec.contract["interface"]["hash"] == sc.interface(rec.contract["capabilities"], w.ad)["hash"] != old_hash
    assert rec.history[-1]["kind"] == "revalidated" and rec.history[-1]["reason_code"] == "REVALIDATED"
    assert lib.status_errors(rec) == [] and rec.status == "admitted_L2"
    pl2, env2 = plugin(w), FlowEnv("flow.p")
    assert "skill__publish_record" in [t.name for t in pl2.tools(TASK)]
    assert pl2.invoke(Ctx(env2), "publish_record", PUB).ok


def test_failed_revalidation_quarantines(base, tmp_path):
    shutil.copytree(base[0], tmp_path / "w")
    w = World(tmp_path / "w", BACKEND, adapter=BrokenPublishAdapter())
    lib = w.lib
    pl, env = plugin(w), FlowEnv("flow.p")
    assert decision(pl.invoke(Ctx(env), "publish_record", PUB))["code"] == "INTERFACE_CHANGED"
    ok, fails = revalidate(lib, lib.current("publish_record"), w.val, reason="schema of publish changed")
    rec = lib.get("publish_record", 1)
    assert not ok and fails and rec.status == "suspect" and lib.lifecycle(rec) == "QUARANTINED"
    assert rec.meta["quarantine"]["code"] == "REVALIDATION_FAILED" and rec.history[-1]["reason_code"] == \
        "REVALIDATION_FAILED"
    assert "publish_record" not in [r.name for r in lib.admitted()]


# ================================================================================================ dependencies
def test_dependency_failure_or_change_queues_revalidation(world):
    lib = world.lib
    kit = SkillsKit(lib, world.ad, TemplateSkillWriter(), world.log, world.val, traces=world.traces,
                    learner_run="swm3_flow")
    out = kit.synthesize_sequence("seq:flowrun/flow.t1#1,4")       # approve_record then publish_record
    assert out["ok"], out
    name = out["name"]
    assert kit.admit(name)["status"] == "admitted_L2"
    comp = lib.current(name)
    assert comp.uses == ["approve_record", "publish_record"] and comp.route_default == "execute"
    deps = comp.contract["dependencies"]["skills"]
    assert [(d["name"], d["version"]) for d in deps] == [("approve_record", 1), ("publish_record", 1)]
    assert all(d["digest"] == lib.current(d["name"]).digest for d in deps)
    # no require in the composite's own code: its precondition was inferred from the validation logs alone
    ent0 = record_entity(P.Param("record_id_0"))
    assert P.FieldEquals(ent0, "status", P.Lit("draft")).key() in \
        {json.dumps(x["pred"], sort_keys=True) for x in comp.contract["pre"] if x["src"] == "inferred"}
    args = {"record_id_0": "rec_a1", "record_id_1": "rec_b1", "channel_1": "news"}
    pl, env = plugin(world), FlowEnv("flow.t1")
    assert pl.invoke(Ctx(env), name, args).ok and env.records["rec_b1"]["status"] == "published"
    # (1) a dependency CHANGED: a new admitted version of approve_record
    assert world.learn("approve_record")["status"] == "admitted_L2"
    assert lib.current("approve_record").version == 2
    env = FlowEnv("flow.t1")
    res = pl.invoke(Ctx(env), name, args)
    d = decision(res)
    assert not res.ok and d["code"] == "DEPENDENCY_CHANGED" and "approve_record" in d["reason"] and env.log == []
    comp = lib.current(name)
    assert comp.meta["revalidate"]["code"] == "DEPENDENCY_CHANGED" and lib.lifecycle(comp) == "VALIDATING"
    assert comp.history[-1]["kind"] == "revalidation_queued"
    assert decision(pl.invoke(Ctx(env), name, args))["code"] == "REVALIDATION_PENDING" and env.log == []
    ok, fails = revalidate(lib, comp, world.val, reason="approve_record changed")
    comp = lib.current(name)
    assert ok, fails
    assert [(d["name"], d["version"]) for d in comp.contract["dependencies"]["skills"]] == \
        [("approve_record", 2), ("publish_record", 1)]
    env = FlowEnv("flow.t1")
    assert plugin(world).invoke(Ctx(env), name, args).ok
    # (2) a dependency FAILED (quarantined, nothing to roll back to that is in service): queued again, not executed
    lib.quarantine(lib.current("publish_record"), "USE_FAILED", "test: dependency taken out of service")
    env = FlowEnv("flow.t1")
    res = plugin(world).invoke(Ctx(env), name, args)
    assert not res.ok and decision(res)["code"] == "DEPENDENCY_CHANGED" and env.log == []
    assert lib.current(name).meta["revalidate"]["code"] == "DEPENDENCY_CHANGED"
    ok, fails = revalidate(lib, lib.current(name), world.val, reason="publish_record is out of service")
    assert not ok and lib.get(name, 1).status == "suspect"          # it cannot be re-validated without it


# ================================================================================================ component wiring
def _system(w):
    return types.SimpleNamespace(root=w.root, repo=w.lib.repo, state={"t": 0}, learner_llm=None)


def _as_validated_elsewhere(w, name="publish_record"):
    """A library whose records were validated under the other backend family (nsbox: real Python)."""
    rec = w.lib.current(name)
    rec.meta = {**rec.meta, "validated_backend": "nsbox"}
    w.lib.save(rec, "test: this record was validated under nsbox")


@pytest.mark.parametrize("on_bind", [True, False])
def test_component_revalidates_a_library_validated_under_another_backend(world, monkeypatch, on_bind):
    monkeypatch.setenv("SWM2_SKILL_BACKEND", BACKEND)
    _as_validated_elsewhere(world)
    assert plugin(world).tools(TASK) and "skill__publish_record" not in [t.name for t in plugin(world).tools(TASK)]
    comp = SkillsComponent(world.root / "ckpt")
    comp.bind(_system(world), llm=FakeLLM([]), adapter=FlowAdapter(), data_dir=world.root, run_id="swm3_bind",
              revalidate_on_bind=on_bind)
    events = [json.loads(x) for x in (world.root / "events.jsonl").read_text().splitlines()]
    queued = next(e for e in events if e["kind"] == "revalidation_queued")["queued"]
    assert [(q["record_id"], q["code"]) for q in queued] == [("s-publish-record-v1", "BACKEND_CHANGED")]
    rec = comp.library.current("publish_record")
    if not on_bind:
        # queued, visible as such, and not offered to the executor ...
        assert rec.meta["revalidate"]["code"] == "BACKEND_CHANGED" and comp.status()["revalidation_queue"] == \
            ["s-publish-record-v1"]
        assert comp.status()["lifecycle"]["s-publish-record-v1"] == "VALIDATING"
        assert "skill__publish_record" not in [t.name for t in comp.plugin(TASK).tools(TASK)]
        out = comp.regress()                                          # ... until the L3 hook processes the queue
        assert out["revalidation"]["revalidated"] == ["s-publish-record-v1"] and out["suspect"] == []
        rec = comp.library.current("publish_record")
    assert "revalidate" not in rec.meta and rec.meta["validated_backend"] == BACKEND and rec.status == "admitted_L2"
    assert rec.history[-1]["reason_code"] == "REVALIDATED" and comp.library.status_errors(rec) == []
    assert comp.status()["revalidation_queue"] == [] and comp.status()["lifecycle"]["s-publish-record-v1"] == "ACTIVE"
    pl, env = comp.plugin(TASK), FlowEnv("flow.p")
    assert "skill__publish_record" in [t.name for t in pl.tools(TASK)]
    assert pl.invoke(Ctx(env), "publish_record", PUB).ok and pl.uses[-1]["backend"] == BACKEND
    # the planner tool is a config flag of the binding, off by default
    assert "skill_plan" not in [t.name for t in pl.tools(TASK)]
    comp2 = SkillsComponent(world.root / "ckpt2")
    comp2.bind(_system(world), llm=FakeLLM([]), adapter=FlowAdapter(), data_dir=world.root, planner_tool=True)
    assert "skill_plan" in [t.name for t in comp2.plugin(TASK).tools(TASK)]


def test_component_queues_an_interface_change_at_bind(world, monkeypatch):
    monkeypatch.setenv("SWM2_SKILL_BACKEND", BACKEND)
    comp = SkillsComponent(world.root / "ckpt")
    comp.bind(_system(world), llm=FakeLLM([]), adapter=NewSchemaAdapter(), data_dir=world.root,
              revalidate_on_bind=False)
    q = {r.name: r.meta["revalidate"]["code"] for r in comp.library.pending_revalidation()}
    assert q == {"publish_record": "INTERFACE_CHANGED", "publish_weak": "INTERFACE_CHANGED"}
    d0 = comp.digest()
    assert comp.revalidate_pending()["revalidated"] == ["s-publish-record-v1", "s-publish-weak-v1"]
    assert comp.library.pending_revalidation() == [] and comp.digest() != d0        # the contract is in the digest


# ================================================================================================ persistence
def test_contracts_history_and_admitted_skills_survive_a_restart_and_execute(base, world, tmp_path):
    before = base[1]
    assert sorted(before) == sorted(ALL)
    for name, b in before.items():
        rec = world.lib.current(name)                               # ``world`` was re-opened from disk
        assert rec.status == b["status"] == "admitted_L2" and rec.full_digest == b["digest"]
        assert rec.contract == b["contract"] and rec.history == b["history"]
        assert world.lib.status_errors(rec) == [] and lifecycle.verify_history(rec) == []
    pl, env = plugin(world), FlowEnv("flow.p")
    assert pl.invoke(Ctx(env), "publish_record", PUB).ok and pl.uses[-1]["post"] == "TRUE"
    # and in a genuinely new process
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from swm3_flow_toy import World, FlowEnv, Ctx\n"
        "from swm2.skills.plugin import SkillsPlugin\n"
        "w = World(Path(sys.argv[1]), 'interp')\n"
        "pl = SkillsPlugin(w.lib, w.ad, backend='interp')\n"
        "env = FlowEnv('flow.p')\n"
        "r = pl.invoke(Ctx(env), 'publish_record', {'record_id': 'rec_p7', 'channel': 'press'})\n"
        "print(json.dumps({'ok': r.ok, 'post': pl.uses[-1]['post'], 'state': env.records['rec_p7'],\n"
        "                  'digests': {x.name: x.full_digest for x in w.lib.admitted()},\n"
        "                  'history': {x.name: len(x.history) for x in w.lib.admitted()}}))\n")
    here = Path(__file__).resolve().parent
    env_vars = {**os.environ, "PYTHONPATH": os.pathsep.join([str(here.parents[2] / "src"), str(here)])}
    shutil.copytree(base[0], tmp_path / "p2")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "p2")], capture_output=True, text=True,
                         env=env_vars, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["ok"] and got["post"] == "TRUE" and got["state"]["status"] == "published"
    assert got["digests"] == {n: b["digest"] for n, b in before.items()}
    assert got["history"] == {n: len(b["history"]) for n, b in before.items()}
    assert all(s in ADMITTED for s in [b["status"] for b in before.values()])
