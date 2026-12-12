"""Independent adversarial audit, round 2, item 4: skill contracts, enforcement, lifecycle, planner, mining and
experiments/swm3/accept_skills.py (commit 764581e92).

Convention (as in round 1): every test asserts the SECURE / EXPECTED behaviour, so every test in THIS file FAILS
today -- each is the minimal reproducer of one finding (docstring: ``FINDING <id> [severity]``, what happens today,
root cause). The claims that held are in test_audit2_skills_pass.py.

MECHANICS ONLY: the toy environment and fake-model provenance of tests/swm2/skills/swm3_flow_toy.py; no LLM, no
network. Nothing in the worktree is modified.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "skills"))

from swm.agent import Task  # noqa: E402

from swm2.skills import lifecycle, planner  # noqa: E402
from swm2.skills import predicates as P  # noqa: E402
from swm2.skills import skill_contract as sc  # noqa: E402
from swm2.skills.capture import Trace, TraceStep  # noqa: E402
from swm2.skills.fakes import TemplateSkillWriter  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402
from swm2.skills.mining import mine  # noqa: E402
from swm2.skills.plugin import SkillsPlugin  # noqa: E402
from swm2.skills.record import Effect, EvidenceItem, RegressionCase  # noqa: E402
from swm2.smap import SMap  # noqa: E402

from swm2_skills_toy import ToyAdapter, ToyEnv  # noqa: E402
from swm3_flow_toy import (PUBLISH_WEAK, SCHEMAS, UNITS, Ctx, FlowAdapter, FlowEnv, World, answer,  # noqa: E402
                           record_entity)

BACKEND = "interp"
SCRIPT = HERE.parents[3] / "experiments" / "swm3" / "accept_skills.py"
SRC = HERE.parents[3] / "src"
PUB = {"record_id": "rec_p7", "channel": "press"}
TASK = Task(id="flow.p", instruction="Publish record rec_p7 to channel press.")
COMPOSITE = "seq_approve_record_publish_record"


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """Four skills admitted through the real ladder plus the composite approve_record -> publish_record."""
    root = tmp_path_factory.mktemp("audit2_skills_base")
    w = World(root, BACKEND)
    w.traces.save(root / "traces.jsonl")
    w.learn_all(("approve_record", "publish_record", "unlock_record", "publish_weak"))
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
    return SkillsPlugin(w.lib, w.ad, run_id="audit2", backend=BACKEND, **kw)


def writes(env) -> list[str]:
    return [a for a, _ in env.log if a != "get_record"]


def hand_edit(lib, rec) -> None:
    with lib.repo.transaction("hand edit", author="someone") as tx:
        tx.put(lib._entry(rec))


def L(action, args, ok, obs, write=False):
    return {"action": action, "args": args, "verdict": "executed", "ok": ok, "key": action, "write": write,
            "obs": obs}


def _forged_candidate(root: Path):
    """A never-validated CANDIDATE whose stored entry is then edited by hand: status, route, fabricated evidence
    items and regression cases (plain data), the lifecycle history simply deleted. No validation run, no audit
    record, no library API call."""
    w = World(root, BACKEND)
    w.traces.save(root / "traces.jsonl")
    src, step, replay = UNITS["publish_record"]
    assert w.kit([answer("publish_record", src, replay)]).synthesize(f"flowrun/flow.t1#{step}")["ok"]
    cand = w.lib.current("publish_record")
    assert cand.status == "candidate" and cand.evidence == [] and w.lib.admitted() == []
    f = copy.deepcopy(cand)
    f.regression_cases = [RegressionCase("c-l1", "flow.t1", replay, "L1", "trace:flowrun/flow.t1#4"),
                          RegressionCase("c-l2a", "flow.t2", replay, "L2", "trace:flowrun/flow.t2#4"),
                          RegressionCase("c-l2b", "flow.t3", replay, "L2", "trace:flowrun/flow.t3#4")]
    use = {"route": "execute", "post": "TRUE", "pre_check": {"allow": True}, "ok": True}
    f.evidence = [EvidenceItem("S", "", "pass"), EvidenceItem("L1", "c-l1", "pass"),
                  EvidenceItem("L2", "c-l2a", "pass"), EvidenceItem("L2", "c-l2b", "pass"),
                  EvidenceItem("L3", "", "pass", detail=use)]
    f.history = []                                    # "predates SWM3": verify_history has nothing to check
    f.status, f.route_default = "admitted_L2", "execute"
    f.effects = [Effect("get_record"), Effect("publish", write=True, post_kind="readback")]
    f.meta = {**f.meta, "validated_backend": BACKEND, "contract": {"version": 3, "cases": [], "writes": {
        "publish": {"min": 1, "max": 1, "count_param": "", "fields": {
            "args.channel": {"kind": "param", "param": "channel", "mode": "eq", "required": True},
            "args.id": {"kind": "param", "param": "record_id", "mode": "eq", "required": True}}}}}}
    taut = {"pred": P.HasCapability("publish").to_dict(), "src": "proposed", "id": "0"}
    f.contract = {"schema": sc.SCHEMA, "version": 1, "capabilities": ["get_record", "publish"], "pre": [taut],
                  "post": [taut], "validation": [{"ok": True}]}
    hand_edit(w.lib, f)
    return World(root, BACKEND)                       # a new "process"


# ================================================================================================ status forgery
def test_f01_forged_evidence_with_deleted_history_is_not_admitted(tmp_path):
    """FINDING SK-01 [HIGH]. Claim: "a hand-edited status does not count as admitted". Today a candidate that was
    never validated becomes ADMITTED/ACTIVE, is offered as an executor tool and runs, after ONE hand-written entry:
    status + fabricated EvidenceItem / RegressionCase / Effect rows + ``history: []``. Root cause: library._status_errors
    (library.py:192-211) trusts evidence rows as plain data (nothing ties an L1/L2 pass to audit.jsonl, a broker
    log or a validator run), and lifecycle.verify_history (lifecycle.py:145) accepts an EMPTY history ("predates
    SWM3"), so deleting the hash chain is cheaper than forging it; the chain itself is unkeyed (lifecycle._hash)."""
    w = _forged_candidate(tmp_path / "s")
    stored = w.lib.get("publish_record", 1)
    pl = plugin(w)
    tools = [t.name for t in pl.tools(TASK)]
    env = FlowEnv("flow.p")
    res = pl.invoke(Ctx(env), "publish_record", PUB)
    executed = (res.ok, writes(env), env.records["rec_p7"]["status"])     # today: (True, ["publish"], "published")
    assert w.lib.status_errors(stored) != [], \
        f"a fabricated evidence list with no lifecycle history verifies; tools={tools}, executed={executed}"
    assert w.lib.admitted() == [] and tools == []
    assert not res.ok and writes(env) == []


def test_f02_accept_skills_fails_on_a_fabricated_root(tmp_path):
    """FINDING SK-02 [HIGH]. accept_skills.py exits 0 / PASS on a system root in which no skill was ever validated
    or executed: the same single forged entry as SK-01 (plus a hand-written L3 "use" row and a tautological
    contract ``HasCapability`` as pre AND post). Root cause: criterion 1 is status_errors (SK-01); criterion 2
    resolves only that a trace id EXISTS in traces.jsonl (accept_skills.py:108-115), never that the case ran;
    criterion 3 only parses the predicates (:135-148); criterion 4 reads self-asserted ``detail`` fields of an
    evidence row (:150-152); criterion 5 re-reads the same forged entry."""
    root = tmp_path / "s"
    _forged_candidate(root)
    e = {**os.environ, "PYTHONPATH": str(SRC)}
    p = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root), "--repo", str(root / "lib"), "--data",
                        str(root), "--allow-fake", "--backend", "interp"], capture_output=True, text=True, env=e,
                       timeout=300)
    rep = json.loads(p.stdout)
    assert p.returncode == 1 and rep["verdict"] == "FAIL", rep.get("reason")


def test_f03_a_hand_edited_contract_is_detected(world):
    """FINDING SK-03 [MED]. The first-class contract of a GENUINELY admitted record can be emptied by a hand edit
    (post, pre and effect changes removed): status_errors stays [], the record stays ACTIVE, and a use that
    published to the WRONG channel is then reported ok=True with postconditions "TRUE". Root cause: lifecycle
    events carry only ``contract_version`` (lifecycle.py:108), never the contract digest, and _status_errors does
    not look at the contract at all."""
    lib = world.lib
    g = copy.deepcopy(lib.current("publish_weak"))
    g.contract = {**g.contract, "pre": [], "post": [],
                  "effects": [{**e, "changes": []} for e in g.contract["effects"]]}
    hand_edit(lib, g)
    w2 = World(world.root, BACKEND)
    stored = w2.lib.current("publish_weak")
    pl, env = plugin(w2), FlowEnv("flow.p")
    pl.tools(TASK)
    env.publish_channel_override = "spam"
    res = pl.invoke(Ctx(env), "publish_weak", PUB)
    assert env.records["rec_p7"]["channel"] == "spam"            # the effect really is wrong
    assert w2.lib.status_errors(stored) != [] or not res.ok, \
        "contract stripped by hand: still admitted, and the false success is reported as ok"


def test_f04_save_cannot_drop_the_contract(world):
    """FINDING SK-04 [MED]. ``SkillLibrary.save`` (the API every evidence / counter update goes through) silently
    stores ``contract = {}`` over an admitted record: no lifecycle event, status_errors stays [], and the plugin then
    runs the skill with NO pre / post enforcement (plugin.py:199 ``fc = rec.contract if ... else None``). Root
    cause: library.py:497 only records a contract event ``if rec.contract and digest differs``."""
    lib = world.lib
    r = copy.deepcopy(lib.current("publish_weak"))
    n_hist = len(r.history)
    r.contract = {}
    try:
        lib.save(r, "evidence update from a stale copy")
    except Exception:  # noqa: BLE001 -- refusing is a secure outcome
        return
    stored = lib.current("publish_weak")
    assert stored.contract, "the contract of an admitted record was erased through save()"
    assert len(stored.history) > n_hist


# ================================================================================================ enforcement bypass
def test_f05_composite_checks_its_components_preconditions_before_writing(world):
    """FINDING SK-05 [MED]. Claim: "preconditions checked before every execution". The admitted composite
    approve_record -> publish_record is invoked where publish_record's ADMITTED precondition (record not locked)
    is observably FALSE: the plugin allows it, the non-idempotent write ``approve`` is executed, then the run stops
    (PARTIAL_EXECUTION). Root cause: a composite's contract is inferred only from its own logs, and
    skill_contract._gates (skill_contract.py:600-601) accepts a read as gating only if the mutated run made NO
    write -- so no precondition of a non-first component can ever be inferred; the components' own contracts are
    never consulted (plugin.invoke evaluates ``rec.contract`` only)."""
    locked = P.FieldEquals(record_entity(P.Param("record_id")), "locked", P.Lit(False))
    comp_pre = {json.dumps(x["pred"], sort_keys=True) for x in world.lib.current("publish_record").contract["pre"]}
    assert locked.key() in comp_pre                              # the component itself knows the condition
    args = {"record_id_0": "rec_a1", "record_id_1": "rec_c1", "channel_1": "news"}     # rec_c1: approved + LOCKED
    pl, env = plugin(world), FlowEnv("flow.t1")
    pl.tools(TASK)
    res = pl.invoke(Ctx(env), COMPOSITE, args)
    assert not res.ok
    assert writes(env) == [], f"a write was made although a component precondition was FALSE: {writes(env)}"


def test_f06_composite_does_not_run_a_component_queued_for_revalidation(world):
    """FINDING SK-06 [MED]. A component (publish_record) is queued for revalidation (INTERFACE_CHANGED: "not
    executed until its cases pass again"); invoked directly it is refused (REVALIDATION_PENDING), but the composite
    that calls it still runs its code and its write. Root cause: skill_contract.staleness (skill_contract.py:858-862)
    and library.sources_for (library.py:236-238) check only ``status in ADMITTED`` and the digest of a dependency,
    not ``meta["revalidate"]`` nor ``status_errors``."""
    lib = world.lib
    lib.queue_revalidation(lib.current("publish_record"), "INTERFACE_CHANGED", "audit: the publish schema changed")
    pl, env = plugin(world), FlowEnv("flow.t1")
    tools = [t.name for t in pl.tools(TASK)]
    assert "skill__publish_record" not in tools                  # directly: not offered
    res = pl.invoke(Ctx(env), COMPOSITE, {"record_id_0": "rec_a1", "record_id_1": "rec_b1", "channel_1": "news"})
    assert not res.ok and "publish" not in writes(env), \
        "the composite executed a component that is queued for revalidation"


def test_f07_candidate_reattempt_path_enforces_the_contract(world):
    """FINDING SK-07 [MED]. sw_port.reattempt.CandidateSkillPlugin (the practice / re-attempt executor tool) runs
    a skill with no status check, no precondition check and no postcondition check, and returns the skill's own
    claim: with the record published to the wrong channel it reports ok=True, where SkillsPlugin.invoke reports
    the false success (POSTCONDITION_FALSE). Root cause: reattempt.py:55-83 calls run_sandboxed directly and never
    goes through enforce.check_pre / check_post although the record carries a contract."""
    from swm2.skills.sw_port import CandidateSkillPlugin
    rec = world.lib.current("publish_weak")
    assert rec.contract and rec.contract["post"]
    env = FlowEnv("flow.p")
    env.publish_channel_override = "spam"
    res = CandidateSkillPlugin(world.lib, world.ad, rec).invoke(Ctx(env), dict(PUB))
    assert env.records["rec_p7"]["channel"] == "spam"
    assert not res.ok, "a false success is returned as ok on the re-attempt path"


# ================================================================================================ predicates
def test_f08_entity_exists_is_not_true_on_an_empty_result():
    """FINDING SK-08 [MED]. ``EntityExists`` is TRUE whenever the read ANSWERS, whatever it answers: an empty search
    result ({"results": []} or []) "exists". Inference emits exactly this predicate as the only postcondition of a
    read-back it cannot tie to a parameter (skill_contract.py:713-714, 726-730), so a write that silently did nothing
    followed by a search that finds nothing satisfies the contract; the planner then says "the goal already holds".
    Root cause: predicates._entity_exists (predicates.py:617-623) tests only ``status == "ok"``."""
    ent = {"type": "search", "action": "search", "args": {"q": {"lit": "acme"}}}
    for obs in (json.dumps({"results": []}), "[]", json.dumps({"records": [], "total": 0})):
        v = P.evaluate(P.EntityExists(ent), P.EvalContext(log=[L("search", {"q": "acme"}, True, obs)]))
        assert v.value is not P.TRUE, f"EntityExists is TRUE on the empty answer {obs}"


def test_f09_a_failed_read_of_an_unavailable_service_is_not_absence():
    """FINDING SK-09 [MED]. UNKNOWN laundered to TRUE through ``Not``: a read that FAILED because the service is
    not connected / not authorised is classified "absent" whenever its error text contains "not found", "404" or
    "no such", so ``Not(EntityExists(x))`` ("create only if it does not exist yet") is TRUE and a create-skill is
    auto-executed on unknown state. Root cause: predicates._observation (predicates.py:518-522) applies
    NOT_FOUND_RE to any failed read and never consults UNAVAILABLE_RE first."""
    ent = {"type": "get", "action": "get", "args": {"q": {"lit": "x"}}}
    for text in ('{"error": "connection not found: the service is not connected"}',
                 '{"error": "401 Unauthorized: no such session"}',
                 '{"error": "HTTP 404: integration disabled, service unavailable"}'):
        v = P.evaluate(P.Not(P.EntityExists(ent)), P.EvalContext(log=[L("get", {"q": "x"}, False, text)]))
        assert v.value is P.UNKNOWN, f"Not(EntityExists) is {v.value.value} on the failed read {text}"


def test_f10_operation_available_is_not_true_from_the_map_after_it_failed_in_this_run():
    """FINDING SK-10 [MED]. The operation FAILED in this very run (error text not in UNAVAILABLE_RE, e.g. a timeout
    or an expired token); without a map the verdict is UNKNOWN, but with a structural map that once saw it succeed
    the verdict is TRUE ("the map saw publish succeed here") -- historical evidence overrides the current
    observation and unlocks the precondition. Root cause: predicates._operation_available (predicates.py:693-701):
    the log loop ``break``s on an unclassified failure and falls through to the map's ``n_for > 0``."""
    m = SMap()
    m["operations"]["publish"] = {"doc_params": {}, "kind": "tool", "read": False,
                                  "ev": {"n_for": 3, "n_against": 0}, "failures": {}}
    log = [L("publish", {}, False, '{"error": "upstream timeout"}', write=True)]
    assert P.evaluate(P.OperationAvailable("publish"), P.EvalContext(log=log)).value is P.UNKNOWN
    v = P.evaluate(P.OperationAvailable("publish"), P.EvalContext(log=log, map=m))
    assert v.value is not P.TRUE, v.reason


def test_f11_predicate_patterns_cannot_stall_the_executor():
    """FINDING SK-11 [LOW]. A (model-proposed) ``ParamMatches`` / ``FieldMatches`` pattern is compiled and run with
    no bound: ``^(a+)+$`` against a 25-character argument takes ~1 s and doubles per character (34 chars: minutes),
    inside SkillsPlugin.invoke's precondition check, on the live executor path. Root cause: predicates._check
    "regex" (predicates.py:197-201) only checks that the pattern compiles; evaluation uses re.search unbounded."""
    try:
        p = P.ParamMatches("x", r"^(a+)+$")
    except P.PredicateError:
        return                                                    # refusing the pattern is a secure outcome
    t = time.time()
    P.evaluate(p, P.EvalContext(args={"x": "a" * 25 + "!"}))
    assert time.time() - t < 0.25, f"one predicate evaluation took {time.time() - t:.2f} s"


# ================================================================================================ vacuous contracts
def _case():
    return ("c1", {"record_id": "rec_b1", "channel": "news"},
            [L("get_record", {"id": "rec_b1"}, True, '{"id": "rec_b1", "status": "approved"}'),
             L("publish", {"id": "rec_b1", "channel": "news"}, True, '{"id": "rec_b1"}', True),
             L("get_record", {"id": "rec_b1"}, True, '{"id": "rec_b1", "status": "published"}')])


def test_f12_tautological_proposed_postconditions_are_not_admitted():
    """FINDING SK-12 [MED]. Claim: "LLM-proposed predicates are admitted only if they hold on validation cases".
    They do hold -- because they cannot fail: ``HasCapability``, ``WriteCountAtMost(999)``, ``ParamNonEmpty`` and
    ``Or(p, Not(p))`` are all admitted as POSTconditions. A contract made of these is "non-empty pre AND post" for
    accept_skills criterion 3 and evaluates TRUE after any run. Root cause: skill_contract.admit_proposed
    (skill_contract.py:794) runs the constructed-violation test for ``kind == "pre"`` only; a proposed
    postcondition needs no case on which it is not TRUE, and ``sc.nontrivial`` is never called by the ladder."""
    taut = [P.HasCapability("publish").to_dict(), P.WriteCountAtMost(999).to_dict(),
            P.ParamNonEmpty("record_id").to_dict(),
            P.Or([P.ParamNonEmpty("zz"), P.Not(P.ParamNonEmpty("zz"))]).to_dict()]
    _pre, post, rejected = sc.admit_proposed({"post": taut}, [_case()], ["get_record", "publish"])
    assert [p.op for p in post] == [], f"admitted as postconditions: {[p.op for p in post]}"
    assert len(rejected) == len(taut)


def test_f13_the_contract_rung_rejects_a_contract_that_says_nothing():
    """FINDING SK-13 [LOW]. The admission rung (admission._contract_rung -> sc.check_on_cases) passes a contract
    with no precondition, no postcondition, no effect change and no invariant: "holds on its own validation cases"
    is vacuously true. (In the toy ladder such a skill ends on the ADVISE route because it has no read-back, so it
    is not auto-executed; the rung itself does not stop it.) Root cause: skill_contract.check_on_cases
    (skill_contract.py:128-147) only iterates what the contract lists; ``nontrivial`` (:978) is dead code."""
    empty = {"schema": sc.SCHEMA, "capabilities": ["get_record", "publish"], "pre": [], "post": [], "effects": [],
             "invariants": []}
    assert not sc.nontrivial(empty)
    assert sc.check_on_cases(empty, [_case()]) != [], "an empty contract passes the contract rung"


# ================================================================================================ planner
@pytest.mark.parametrize("goal", [P.WriteCountAtMost(0), P.HasCapability("publish"), P.WritesWithin(["publish"]),
                                  P.ParamNonEmpty("channel")], ids=lambda g: g.op)
def test_f14_planner_does_not_report_a_vacuous_goal_as_reached(world, goal):
    """FINDING SK-14 [MED]. ``achieve`` / the ``skill_plan`` tool return ok=True, "the goal already holds", for goals
    that say nothing about the environment: an invariant over an EMPTY broker log, a declared capability, or a
    parameter the caller itself passed in ``given``. No read is issued. Root cause: planner.plan / achieve
    (planner.py:232, 375) evaluate any predicate kind through StateView with ``log=[]``; only FieldEquals /
    EntityExists are observable state, the rest are TRUE by construction (the docstring restricts goals to those
    atoms, the code does not)."""
    env = FlowEnv("flow.x")
    res = planner.achieve(plugin(world, planner=True), Ctx(env), goal, given={"channel": "press"})
    assert not res["ok"], f"vacuous goal {goal.op} reported reached with reads {env.log}: {res['explanation']}"


# ================================================================================================ rollback
class NewSchemaAdapter(FlowAdapter):
    """The publish operation's documented schema changed (a new field)."""
    schemas = [s if s["function"]["name"] != "publish" else
               {"type": "function", "function": {"name": "publish", "description": "Publish (v2)", "parameters": {
                   "type": "object", "properties": {"id": {"type": "string"}, "channel": {"type": "string"},
                                                    "audience": {"type": "string"}}}}} for s in SCHEMAS]


def test_f15_rollback_does_not_put_a_stale_version_back_as_active(world):
    """FINDING SK-15 [LOW]. Rollback restores the superseded version on its OLD evidence only: with the publish
    schema changed since it was validated (staleness == INTERFACE_CHANGED) version 1 comes back as ACTIVE and is
    offered as an executor tool (the first invocation then refuses and queues it). Root cause: library.rollback
    (library.py:586) re-checks provenance / evidence / history (``_status_errors``), not ``staleness`` and not the
    regression cases."""
    res = world.learn("publish_record", code=PUBLISH_WEAK.replace("publish_weak", "publish_record"))
    assert res["status"] == "admitted_L2"
    w = World(world.root, BACKEND, adapter=NewSchemaAdapter())
    w.lib.quarantine(w.lib.current("publish_record"), "USE_FAILED", "audit: version 2 failed in use")
    cur = w.lib.current("publish_record")
    assert cur.version == 1 and sc.staleness(cur, w.lib, w.ad)[0] == "INTERFACE_CHANGED"
    assert w.lib.lifecycle(cur) != "ACTIVE", "a version whose interface changed was rolled back to ACTIVE"
    assert "skill__publish_record" not in [t.name for t in plugin(w).tools(TASK)]


# ================================================================================================ mining
def _email(ref: str, tid: str, to: str, subject: str, body: str, cc: str = "") -> Trace:
    env = ToyEnv(ref)
    args = {"to": to, "subject": subject, "body": body, **({"cc": cc} if cc else {})}
    ok, obs = env.execute("send_email", args)
    mid = json.loads(obs)["id"]
    ok2, obs2 = env.execute("get_message", {"id": mid})
    assert ok and ok2
    return Trace(f"mine/{tid}", "toy", ref, "t", [TraceStep(0, "send_email", args, ok, obs),
                                                  TraceStep(1, "get_message", {"id": mid}, ok2, obs2)],
                 {"success": True}, "test")


def test_f16_one_instance_run_twice_is_not_a_recurring_pattern():
    """FINDING SK-16 [MED]. Mining counts support in TRACE ids, not distinct instances: the same task instance run
    twice (a re-run, a retry, two arms of an experiment) gives a "recurring" pattern with support 2 and ZERO
    parameters -- recipient, subject and body of that one instance are baked in as constants. Root cause:
    mining.mine (mining.py:230-234) keys occurrences by ``t.trace_id``; ``instance_ref`` is carried but never used
    for support, and ``const`` only needs equality across the occurrences (:250)."""
    same = [_email("toy.t1", "run1", "ann@a.example", "Renewal", "Your plan renews soon."),
            _email("toy.t1", "run2", "ann@a.example", "Renewal", "Your plan renews soon.")]
    pats = mine(same, ToyAdapter())
    leaked = [c["value"] for m in pats for c in m.consts]
    assert pats == [] or not leaked, f"instance-specific candidate from ONE instance; constants: {leaked}"


def test_f17_optional_field_variants_are_one_candidate():
    """FINDING SK-17 [LOW]. The same procedure (send_email -> get_message of the returned id) done with and without
    an optional request field yields TWO candidates, never collapsed: the request's field NAMES are part of the
    step signature (mining.signature, mining.py:103-105) and collapse() only compares patterns whose write
    signatures are identical (:314)."""
    traces = [_email("toy.t1", "a", "a@x.example", "S a", "Body of a"),
              _email("toy.t2", "b", "b@x.example", "S b", "Body of b"),
              _email("toy.t3", "c", "c@x.example", "S c", "Body of c", cc="boss-c@x.example"),
              _email("toy.t4", "d", "d@x.example", "S d", "Body of d", cc="boss-d@x.example")]
    pats = [m for m in mine(traces, ToyAdapter()) if any("send_email" in s for s in m.sigs)]
    assert len(pats) == 1, [m.sigs for m in pats]


# ================================================================================================ expr forms
@pytest.mark.parametrize("fmt", ["{:>99999}", "{!r}", "{:10}", "{:>2000000000}"])
def test_f18_fmt_takes_only_plain_placeholders(fmt):
    """FINDING SK-18 [MED]. The grammar says ``fmt`` is "a text with one '{}' per argument"; the validator accepts
    conversions and format SPECS (``{!r}``, ``{:>2000000000}``). A (model-proposed) predicate with a width spec
    makes ``resolve`` build a string of that size in the HOST process (predicate evaluation is not sandboxed and
    not byte-accounted): 2 GB from one 40-character predicate, at admission (admit_proposed evaluates it) and in
    every precondition check. Root cause: predicates._check_expr (predicates.py:138-143) collects the field names
    of placeholders that have a spec or conversion but only rejects NAMED fields (``any(f != "")``); spec and
    conversion are never inspected."""
    with pytest.raises(P.PredicateError):
        P.ParamCompare("x", "==", {"fmt": fmt, "args": [{"lit": 1}]})
