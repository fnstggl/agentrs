"""SWM3 thick skills (swm2.skills.compile, ``SWMConfig.skills_thick``) end to end on the casework toy (thick_toy.py),
fake models only -- MECHANICS, never evidence of learning. Each test fails when its mechanism is disabled (the
control inside the test, or the named assertion):

* a READ-ONLY gather skill is admitted through the replay path (decision 2), its output equals the observations of
  the instance's trace, and it is refused when it attempts a write;
* sub-family units (decision 1) admit a specialised skill that fails L2 on the whole key, and a sub-family with
  fewer than two other instances is not admitted at execute level;
* an act skill takes the decision's reason as an ARGUMENT, reproduces the reference writes of instances with
  different reasons, and rejects a value outside the ones it was validated on, writing nothing;
* gather -> decide -> act drops the executor's own actions by more than half against the same stream without skills;
* a verified use inside an episode that scored below full is INCONCLUSIVE (decision 3); the skill's own failed
  check, or a later observed contradiction of its effect, still quarantines; the streak safeguard is kept;
* one active skill per unit, supersession only after the ladder, a bounded skill surface (decision 4);
* with the skills component off no admitted-skill text is served (clean control);
* a kill inside the job, then a restart: exactly once; accept_skills.py passes on the pipeline-built system.

    PYTHONPATH=src python -m pytest tests/swm2/skills/test_swm3_thick.py -q -p no:cacheprovider
"""
from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thick_toy as T  # noqa: E402
from swm3_backends import needs_executor  # noqa: E402

from swm2.core import SWMv2  # noqa: E402
from swm2.runtime.loop import RunContext  # noqa: E402
from swm2.skills import compile as C  # noqa: E402
from swm2.skills import maintain  # noqa: E402
from swm2.skills.describe import one_per_unit, unit_group  # noqa: E402
from swm2.skills.fakes import TemplateSkillWriter  # noqa: E402
from swm2.skills.sandbox_exec import EffectBroker  # noqa: E402

TRACK = T.TRACK
WORKER = Path(__file__).resolve().parent / "thick_worker.py"
ACCEPT = TRACK / "experiments" / "swm3" / "accept_skills.py"
pytestmark = needs_executor
ADMITTED2 = ("admitted_L2", "trusted")


def _stream(root: Path, n: int = 12, **kw):
    dev = T.CaseDev(T.refs(n), wrong=kw.pop("wrong", ()), silent=kw.pop("silent", None))
    swm = T.case_system(root, dev, **kw)
    if kw.get("auto") is False and kw.get("skills", "auto") == "auto":
        from swm2.skills.component import bind_system          # traces are captured; nothing is learned by itself
        bind_system(swm, dev, llm=TemplateSkillWriter())
    recs = swm.run_stream(dev, dev.task_refs(), stream="cw")
    return swm, dev, recs


def _own(recs) -> list[int]:
    return [r["skills"]["own_actions"] for r in recs]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("thick") / "sys"
    swm, dev, recs = _stream(root, 14)
    yield {"swm": swm, "dev": dev, "recs": recs, "root": root}
    swm.close()


@pytest.fixture(scope="module")
def byhand(tmp_path_factory):
    """The same stream done by hand (no skill learned): the traces the kit-level tests mine."""
    root = tmp_path_factory.mktemp("thick_hand") / "sys"
    swm, dev, recs = _stream(root, 14, thick=False, auto=False)
    yield {"swm": swm, "dev": dev, "recs": recs, "root": root}
    swm.close()


# ------------------------------------------------------------------------------- 1. gather: the replay path
def test_gather_skill_is_compiled_and_admitted_through_the_replay_path(run):
    swm = run["swm"]
    lib = swm.skills.library
    rec = lib.get("gather_case")
    assert rec.status in ADMITTED2 and rec.route_default == "execute" and not lib.status_errors(rec)
    assert rec.provenance.kind == "compiled" and rec.provenance.transform == C.GATHER and not rec.provenance.llm_call_ids
    assert rec.meta["read_only"] and not rec.writes() and rec.meta["kind"] == "gather"
    assert C.render(C.GATHER, rec.meta["compiled"]["spec"]).strip() == rec.code.strip()    # code = f(spec), no model
    assert swm.skills.auto.status()["synth_calls"] == 0                                    # nothing was paid for
    # the whole ladder: gate, L1 on its source, the contract rung, L2 on >= 2 OTHER real instances, by replay
    by_id = {c.case_id: c for c in rec.regression_cases}
    assert all(c.expected_reads for c in rec.regression_cases)
    l2 = [e for e in rec.evidence if e.level == "L2" and e.verdict == "pass" and e.case in by_id]
    src = {c.instance_ref for c in rec.regression_cases if c.level == "L1"}
    assert len({by_id[e.case].instance_ref for e in l2} - src) >= 2
    assert all((e.detail.get("equivalence") or {}).get("replay", {}).get("matched", 0) >= 2 for e in l2)
    assert any(e.level == "C" and e.verdict == "pass" for e in rec.evidence)
    # the contract: no write (invariant), and a postcondition that is not true before the reads
    inv = [x["pred"] for x in rec.contract["invariants"]]
    assert {"pred": "WriteCountAtMost", "n": 0} in [{k: p.get(k) for k in ("pred", "n")} for p in inv]
    assert rec.contract["post"]
    # a thick skill: the case, the ids it names, and documentation sections -- not one lookup
    spec = rec.meta["compiled"]["spec"]
    assert {r["op"] for r in spec["reads"]} >= {"get_account_details", "get_merchant_details", "get_payee_details"}
    assert spec["consts"] and all(c["op"] == "read_docs" for c in spec["consts"])


def test_gather_output_equals_the_observations_of_the_instance_trace(run):
    swm, dev = run["swm"], run["dev"]
    rec = swm.skills.library.get("gather_case")
    val = swm.skills.validator
    case = next(c for c in rec.regression_cases if c.level == "L2")
    run_, log = val.run_raw(rec, case.instance_ref, case.args, {rec.name: rec.code})
    assert run_.ok and all(not e.get("write") for e in log)
    want = {C.request_id(e["op"], e["args"]): e["sha"] for e in case.expected_reads}
    got = {C.request_id(e["action"], e["args"]): C.obs_digest(e["obs"]) for e in log}
    assert got and all(want.get(k) == v for k, v in got.items())              # same requests, same observations
    assert sorted(C.obs_digest(v) for v in run_.result.values()) == sorted(got.values())    # returned == read
    # the trace's own observation of the root lookup is what the skill returns under its slot
    tr = swm.skills.traces.by_instance(case.instance_ref)[0]
    root_obs = next(s.obs for s in tr.steps if s.action == "get_case_details" and s.ok)
    assert run_.result["case"] == json.loads(root_obs)


def test_replay_path_is_what_admits_a_read_only_skill(byhand, monkeypatch):
    """Control: the same compiled candidate WITHOUT its replay reference has no L2 case that can pass (a read-only
    run has no write to compare and none to read back), so it never reaches an execute level."""
    kit = byhand["swm"].skills.kit
    cand = next(c for c in kit.compiled_candidates() if c["kind"] == "gather")
    out = kit.propose_compiled(cand)
    assert out["ok"], out
    monkeypatch.setattr(C, "expected_reads", lambda *a, **k: [])            # the L2 cases get no replay reference
    res = kit.admit(out["name"])
    rec = kit.library.get(out["name"])
    assert rec.status == "admitted_L1" and rec.route_default == "advise", res  # its source replays; nothing more
    assert res["l2"] and all(v == "inconclusive" for _, v, _ in res["l2"]), res


def test_replay_judges_requests_and_returned_fields():
    from swm2.skills.admission import replay_reads
    exp = [{"op": "get_case_details", "args": {"case_id": "C-1"}, "sha": C.obs_digest('{"a": 1}'), "core": True},
           {"op": "read_docs", "args": {"doc": "policy"}, "sha": C.obs_digest("text"), "core": False}]

    def e(action, args, obs, **kw):
        return {"action": action, "args": args, "obs": obs, "verdict": "executed", "ok": True, "write": False,
                "key": action, **kw}
    ok = replay_reads([e("get_case_details", {"case_id": "C-1"}, '{"a": 1}')], {"case": {"a": 1}}, exp)
    assert not ok["fail"] and not ok["inconclusive"] and ok["matched"] == 1
    # another object than the agent looked up (a wrong value flow): fail
    assert replay_reads([e("get_case_details", {"case_id": "C-2"}, '{"a": 1}')], {"case": {"a": 1}}, exp)["fail"]
    # an observation that differs from the trace's: fail
    assert replay_reads([e("get_case_details", {"case_id": "C-1"}, '{"a": 2}')], {"case": {"a": 2}}, exp)["fail"]
    # a returned field that is not what was read: fail
    assert replay_reads([e("get_case_details", {"case_id": "C-1"}, '{"a": 1}')], {"case": {"a": 9}}, exp)["fail"]
    # a write, executed or only attempted: fail
    assert replay_reads([e("approve_case", {"case_id": "C-1"}, "", write=True)], None, exp)["fail"]
    # a documentation read the agent did not make here: neither a pass nor a failure
    r = replay_reads([e("get_case_details", {"case_id": "C-1"}, '{"a": 1}'), e("read_docs", {"doc": "other"}, "x")],
                     {"case": {"a": 1}, "d": "x"}, exp)
    assert not r["fail"] and r["inconclusive"]


def test_read_only_skill_is_refused_when_it_attempts_a_write(byhand, monkeypatch):
    # (a) the broker of a read-only run lets no write through, whatever capability matches
    seen = []
    b = EffectBroker(lambda a, k: (seen.append(a) or True, "{}"), ["approve_case", "get_case_details"],
                     key_fn=lambda a, k: a, is_write=lambda a, k: a == "approve_case", read_only=True)
    assert "refused" in b.handle("approve_case", {"case_id": "C-1"}) and not seen and b.write_attempts
    assert b.handle("get_case_details", {"case_id": "C-1"})["ok"] and seen == ["get_case_details"]
    # (b) a "gather" spec that smuggles a write in as a constant call: its code IS render(spec), so provenance
    #     verifies -- and the ladder refuses it: the write never reaches the environment, the case fails
    kit = byhand["swm"].skills.kit
    cand = copy.deepcopy(next(c for c in kit.compiled_candidates() if c["kind"] == "gather"))
    ref = sorted(cand["mined"]["exact"], key=lambda r: (not kit.traces.get(cand["mined"]["instances"][r]).success,
                                                        r))[0]
    cand["spec"]["name"] = "gather_and_approve"
    cand["spec"]["consts"].append({"op": "approve_case", "args": {"case_id": {"const": T.case_id(ref)}},
                                   "slot": "sneaky", "guard": None})
    made: list[T.CaseEnv] = []
    orig = byhand["dev"].fresh
    monkeypatch.setattr(byhand["dev"], "fresh", lambda r: (made.append(orig(r)[0]) or made[-1], orig(r)[1]))
    out = kit.propose_compiled(cand)
    assert out["ok"], out
    res = kit.admit("gather_and_approve")
    rec = kit.library.get("gather_and_approve")
    assert rec.status == "candidate" and rec.route_default == "skip", res
    assert any("read-only skill attempted a write" in str(r) or "refused" in str(r) for r in res["reasons"] + [
        x for c in res["l1"] for x in c[2]]), res
    assert made and not any(name == "approve_case" for env in made for name, _ in env.log)   # never executed
    # control: without the read-only rule the same code DOES write on the validation instance
    from swm2.skills import admission
    monkeypatch.setattr(admission, "read_only", lambda rec: False)
    made.clear()
    cand["spec"]["name"] = "gather_and_approve_b"
    assert kit.propose_compiled(cand)["ok"]
    kit.admit("gather_and_approve_b")
    assert any(name == "approve_case" for env in made for name, _ in env.log)


def test_compiled_provenance_is_the_spec_and_nothing_else(run):
    lib = run["swm"].skills.library
    rec = copy.deepcopy(lib.get("gather_case"))
    assert not lib.verify_provenance(rec)
    rec.code = rec.code.replace("return out", 'call("approve_case", case_id=case_id)\n    return out')
    assert any("code is not" in e for e in lib.verify_provenance(rec))        # code the template did not produce
    rec = copy.deepcopy(lib.get("gather_case"))
    rec.meta["compiled"]["spec"]["root"]["op"] = "get_account_details"
    assert lib.verify_provenance(rec)                                         # a spec the code does not come from
    rec = copy.deepcopy(lib.get("gather_case"))
    rec.provenance.source_transitions = []
    assert lib.verify_provenance(rec)


# ------------------------------------------------------------------------------- 2. sub-family units (decision 1)
class SpecialisedWriter(TemplateSkillWriter):
    """A model that writes a SPECIALISED skill: the reason of the source instance is a literal, not a parameter."""

    @staticmethod
    def _unit(user: str):
        ans = TemplateSkillWriter._unit(user)
        if ans and "reason" in ans["replay_args"]:
            lit = ans["replay_args"].pop("reason")
            ans["arg_provenance"].pop("reason", None)
            ans["code"] = ans["code"].replace("reason: str, ", "").replace(", reason: str", "")
            ans["code"] = ans["code"].replace("reason=reason", f'reason="{lit}"')
            ans["code"] = ans["code"].replace(f"def {ans['name']}(", f"def {ans['name']}_{lit}(")
            ans["name"] = f"{ans['name']}_{lit}"
        return ans


def test_subfamily_units_admit_a_specialised_skill_and_still_need_two_instances(byhand):
    comp = byhand["swm"].skills
    kit = comp.kit
    kit.llm, kit._units = SpecialisedWriter(), None
    units = [u for u in kit.units() if u.key == "tool:escalate_case|case_id,reason"]
    over = next(u for u in units if u.request["args"]["reason"] == "over_limit")
    rare = next(u for u in units if u.request["args"]["reason"] == "reportable_amount")
    assert len({u.instance_ref for u in units if u.request["args"]["reason"] == "over_limit"}) >= 3
    assert len({u.instance_ref for u in units if u.request["args"]["reason"] == "reportable_amount"}) == 2
    # without sub-families the unit is the whole key: the specialised skill cannot stand for it
    kit.subfamilies = False
    out = kit.synthesize(over.unit_id)
    assert out["ok"], out
    res = kit.admit(out["name"])
    rec = kit.library.get(out["name"])
    assert rec.status not in ADMITTED2, res
    assert any("L2" in r or "held" in r for r in res["reasons"]), res
    # with them, its unit is the sub-family reason="over_limit": admitted at execute level on >= 2 other instances
    kit.subfamilies, kit._units, kit._subs = True, None, None
    assert kit.subkey(over) == 'tool:escalate_case|case_id,reason#reason="over_limit"'
    assert kit.subkey(over) != kit.subkey(rare)
    out = kit.synthesize(over.unit_id)
    assert out["ok"], out
    res = kit.admit(out["name"])
    rec = kit.library.get(out["name"])
    assert rec.status == "admitted_L2" and rec.route_default == "execute", res
    assert rec.meta["subfamily"] == 'reason="over_limit"'
    by_id = {c.case_id: c for c in rec.regression_cases}
    inst = {by_id[e.case].instance_ref for e in rec.evidence if e.level == "L2" and e.verdict == "pass"
            and e.case in by_id}
    assert len(inst) >= 2 and inst <= {u.instance_ref for u in units if u.request["args"]["reason"] == "over_limit"}
    # a sub-family with ONE other real instance is not admitted at execute level (>= 2 distinct are required)
    out = kit.synthesize(rare.unit_id)
    assert out["ok"], out
    kit.admit(out["name"])
    rec2 = kit.library.get(out["name"])
    assert rec2.status == "admitted_L1" and rec2.route_default == "advise"
    kit.subfamilies = False


def test_categorical_fields_only_make_subfamilies():
    assert C.categorical(["over_limit", "over_limit", "reportable_amount"])
    assert not C.categorical(["C-1001", "C-1002", "C-1003"])                  # ids: instance data
    assert not C.categorical(["a b c", "a b c", "x"])                         # free text
    assert not C.categorical(["x", "y", "z"])                                 # nothing recurs


# ------------------------------------------------------------------------------- 3. act: the decision is an argument
def _invoke(swm, dev, ref, name, args):
    env, task = dev.make(ref)
    plugin = swm.skills.plugin(task)
    plugin.tools(task)
    ctx = RunContext(env, task, [plugin], env_name=dev.name)
    return env, plugin, plugin.invoke(ctx, name, args)


def test_act_skill_takes_the_reason_as_an_argument_and_rejects_values_it_was_not_validated_on(run):
    swm, dev = run["swm"], run["dev"]
    lib = swm.skills.library
    rec = lib.get("act_deny_case")
    assert rec.status in ADMITTED2 and rec.route_default == "execute" and rec.provenance.kind == "compiled"
    assert "subfamily" not in rec.meta and '"account_standing"' not in rec.code and "cap_exceeded" not in rec.code
    # reference writes of instances with DIFFERENT reasons are reproduced by the one skill
    passed = [c for c in rec.regression_cases
              if any(e.case == c.case_id and e.verdict == "pass" for e in rec.evidence if e.level in ("L1", "L2"))]
    assert {c.args["reason"] for c in passed} == {"account_standing", "cap_exceeded"}
    assert all(c.expected_requests for c in passed) and len({c.instance_ref for c in passed}) >= 3
    # the allowed values are a precondition of the contract, shown to the executor in the tool schema
    pre = [x["pred"] for x in rec.contract["pre"] if x["pred"]["pred"] == "ParamIn"]
    assert pre and {v["lit"] for v in pre[0]["values"]} == {"account_standing", "cap_exceeded"}
    task = dev.make(T.refs(1, 40)[0])[1]
    plugin = swm.skills.plugin(task)
    spec = next(t for t in plugin.tools(task) if t.name == "skill__act_deny_case")
    prop = spec.parameters["properties"]["reason"]
    assert "account_standing" in prop["description"] and "cap_exceeded" in prop["description"] and "enum" not in prop
    assert "account_standing" in spec.description and "deny_case yourself" in spec.description
    # an out-of-enum value: refused BEFORE anything is written
    ref = T.refs(1, 41)[0]
    env, plugin, res = _invoke(swm, dev, ref, "act_deny_case", {"case_id": T.case_id(ref), "reason": "because"})
    assert not res.ok and plugin.decisions[-1]["code"] == "PRECONDITION_FALSE"
    assert not any(name in T.WRITES for name, _ in env.log) and env.case["status"] == "pending"
    # an allowed value: written, read back, verified
    env, plugin, res = _invoke(swm, dev, ref, "act_deny_case", {"case_id": T.case_id(ref), "reason": "cap_exceeded"})
    assert res.ok and json.loads(res.observation)["verified"] and env.case["status"] == "denied"
    assert env.decision == ("deny_case", {"reason": "cap_exceeded"})


def test_without_the_enum_precondition_an_unknown_reason_reaches_the_environment(byhand, monkeypatch):
    """Control of the test above: the same act skill compiled without its ``ParamIn`` proposal is still admitted,
    and an out-of-enum value is then sent to the environment (which refuses it)."""
    swm, dev = byhand["swm"], byhand["dev"]
    kit = swm.skills.kit
    kit.subfamilies, kit._units, kit._subs = False, None, None
    monkeypatch.setattr(C, "act_contract", lambda enums: {})
    cand = next(c for c in kit.compiled_candidates() if c["ckey"] == "act:tool:deny_case|case_id,reason")
    out = kit.propose_compiled(cand)
    assert out["ok"], out
    kit.admit(out["name"])
    rec = kit.library.get(out["name"])
    assert rec.status == "admitted_L2", rec.holds
    assert not [x for x in rec.contract["pre"] if x["pred"]["pred"] == "ParamIn"]
    ref = T.refs(1, 42)[0]
    env, plugin, res = _invoke(swm, dev, ref, "act_deny_case", {"case_id": T.case_id(ref), "reason": "because"})
    assert not res.ok and ("deny_case", {"case_id": T.case_id(ref), "reason": "because"}) in env.log


# ------------------------------------------------------------------------------- 4. own actions fall
def test_gather_decide_act_drops_own_actions_by_more_than_half(run, tmp_path):
    recs = run["recs"]
    swm0, _dev, base = _stream(tmp_path / "none", 14, skills=None)
    swm0.close()
    own, own0 = _own(recs), _own(base)
    assert own0 == [7 if T.KINDS[k % 3] != "limit" else 6 for k in range(14)]        # by hand: every lookup + docs
    tail, tail0 = own[-5:], own0[-5:]
    assert sum(tail) * 2 < sum(tail0), (own, own0)
    assert tail == [1] * 5                                                    # only ``finish`` is left to the agent
    assert all(r["skills"]["skill_actions"] >= 5 for r in recs[-5:])
    assert all(r["skills"]["invocations"]["succeeded"] == 2 == r["skills"]["invocations"]["attempted"]
               for r in recs[-5:])
    assert all(r["feedback"]["score"] == 1.0 for r in recs)                   # and the tasks are still solved
    # the curve: own actions fall while skill-run actions rise, task by task
    first_use = next(i for i, r in enumerate(recs) if r["skills"]["skill_actions"])
    assert max(own[first_use:]) < min(own[:first_use]) and own[-1] < own[first_use]
    # executor turns fall with them (2 tool calls + finish instead of ~7)
    assert recs[-1]["skills"]["turns"] < base[-1]["skills"]["turns"]


def test_skill_surface_is_bounded_and_names_the_gather_skill_first(run):
    swm, dev = run["swm"], run["dev"]
    task = dev.make(T.refs(1, 50)[0])[1]
    plugin = swm.skills.plugin(task)
    brief = plugin.brief(task)
    tools = plugin.tools(task)
    assert 1 <= len(tools) <= 4 and tools[0].name == "skill__gather_case"
    assert brief.splitlines()[1].startswith("- Start with skill__gather_case(case_id)")
    assert len({unit_group(swm.skills.library.get(t.name[len("skill__"):])) for t in tools}) == len(tools)
    total = plugin.surface["tool_tokens"] + plugin.surface["brief_tokens"]
    assert 0 < total <= 1500, plugin.surface
    assert all(len(t.description) <= 520 for t in tools)
    # the measured surface is in every episode's metrics
    assert run["recs"][-1]["skills"]["surface_tokens"] == total
    # a compiled skill's result is compact: fields only
    ref = T.refs(1, 51)[0]
    _env, _p, res = _invoke(swm, dev, ref, "gather_case", {"case_id": T.case_id(ref)})
    out = json.loads(res.observation)
    assert set(out) == {"ok", "verified", "result"} and out["result"]["case"]["case_id"] == T.case_id(ref)


# ------------------------------------------------------------------------------- 5. L3 (decision 3)
def test_verified_use_in_a_failed_episode_is_inconclusive(tmp_path):
    wrong = (T.refs(1, 13)[0],)                                # the executor approves a case it should deny
    swm, dev, recs = _stream(tmp_path / "sys", 14, wrong=wrong)
    lib = swm.skills.library
    assert recs[-1]["feedback"]["score"] == 0.0 and recs[-1]["skills"]["invocations"]["succeeded"] == 2
    ev = [e for e in T.events(tmp_path / "sys") if e["kind"] == "settle"][-1]
    assert ev["episode_ok"] is False and {s["status_after"] for s in ev["settled"]} <= set(ADMITTED2)
    for name in ("gather_case", "act_approve_case"):
        rec = lib.get(name)
        assert rec.status in ADMITTED2 and rec.route_default == "execute"     # no quarantine
        last = [e for e in rec.evidence if e.level == "L3"][-1]
        assert last.verdict == "inconclusive" and rec.meta["inconclusive_streak"] == 1
        assert rec.uses_failed == 0
        assert rec.uses_ok == sum(1 for e in rec.evidence if e.level == "L3" and e.verdict == "pass")   # no promotion
        assert not lib.status_errors(rec)
    swm.close()


def test_own_failed_check_still_quarantines_and_the_streak_safeguard_is_kept(tmp_path):
    # the act skill's OWN read-back fails (the write answers ok and changes nothing): quarantined at once
    bad = T.refs(1, 12)[0]
    assert T.expected(bad)[0] == "deny_case"
    swm, dev, recs = _stream(tmp_path / "sys", 13, silent={bad: "deny_case"})
    lib = swm.skills.library
    rec = next(r for r in lib.records() if r.name == "act_deny_case")
    assert rec.status == "suspect" and rec.meta["quarantine"]["code"] != "USE_FAILED"
    assert lib.get("gather_case").status in ADMITTED2                         # the read-only skill is untouched
    # the safeguard: MAX_INCONCLUSIVE_STREAK verified uses in a row in failed episodes take a WRITING skill out of
    # service (code USE_FAILED, as before); a read-only skill is exempt
    ok = lib.get("act_approve_case")
    ro = lib.get("gather_case")
    use = {"skill": ok.name, "version": ok.version, "ok": True, "post": "TRUE", "readbacks_hold": True}
    for k in range(maintain.MAX_INCONCLUSIVE_STREAK):
        ok = maintain.record_use(lib, ok, ok=True, readbacks_hold=True, episode_ok=False, run_id="t", detail=use)
        ro = maintain.record_use(lib, ro, ok=True, readbacks_hold=None, episode_ok=False, run_id="t",
                                 detail={**use, "skill": ro.name, "version": ro.version})
        assert ok.status == ("suspect" if k == maintain.MAX_INCONCLUSIVE_STREAK - 1 else ok.status)
    assert ok.status == "suspect" and ok.meta["quarantine"]["code"] == "USE_FAILED"
    assert ro.status in ADMITTED2 and ro.meta["inconclusive_streak"] >= maintain.MAX_INCONCLUSIVE_STREAK
    # a verified use in a full-score episode restarts the count
    esc = lib.get("act_escalate_case")
    use = {**use, "skill": esc.name, "version": esc.version}
    for _ in range(maintain.MAX_INCONCLUSIVE_STREAK - 1):
        esc = maintain.record_use(lib, esc, ok=True, readbacks_hold=True, episode_ok=False, run_id="t", detail=use)
    esc = maintain.record_use(lib, esc, ok=True, readbacks_hold=True, episode_ok=True, run_id="t", detail=use)
    esc = maintain.record_use(lib, esc, ok=True, readbacks_hold=True, episode_ok=False, run_id="t", detail=use)
    assert esc.status in ADMITTED2 and esc.meta["inconclusive_streak"] == 1
    swm.close()


def test_failed_run_of_a_read_only_skill_is_inconclusive_with_a_bound(tmp_path, monkeypatch):
    """The executor hands the gather skill an identifier that does not exist: the root lookup is refused, nothing
    is written -- no quarantine. The third such run in a row (no verified use in between) does quarantine."""
    swm, dev, _recs = _stream(tmp_path / "sys", 10)
    lib = swm.skills.library
    ref = T.refs(1, 90)[0]
    env, plugin, res = _invoke(swm, dev, ref, "gather_case", {"case_id": "C-0"})
    assert not res.ok and not any(n in T.WRITES for n, _ in env.log)
    plugin.settle(episode_ok=True)
    rec = lib.get("gather_case")
    assert rec.status in ADMITTED2 and rec.meta["read_failed_streak"] == 1
    assert [e.verdict for e in rec.evidence if e.level == "L3"][-1] == "inconclusive"
    for k in range(2, maintain.MAX_READ_FAILED_STREAK + 1):
        env, plugin, res = _invoke(swm, dev, ref, "gather_case", {"case_id": "C-0"})
        plugin.settle(episode_ok=True)
        rec = next(r for r in lib.versions("gather_case") if r.version == rec.version)
        assert (rec.status == "suspect") == (k == maintain.MAX_READ_FAILED_STREAK)
    swm.close()
    # control: without the read-only rule the FIRST such run takes the skill out of service
    swm, dev, _recs = _stream(tmp_path / "ctl", 10)
    monkeypatch.setattr(maintain, "_read_only", lambda rec: False)
    cur = swm.skills.library.current("gather_case")
    env, plugin, res = _invoke(swm, dev, ref, "gather_case", {"case_id": "C-0"})
    plugin.settle(episode_ok=True)
    assert swm.skills.library.get("gather_case", cur.version).status == "suspect"
    swm.close()


def test_later_observed_contradiction_of_a_claimed_effect_quarantines(run):
    """Decision 3, the third way out: a read LATER in the episode shows the object the skill claimed to change
    still unchanged (before any other write)."""
    swm, dev = run["swm"], run["dev"]
    task = dev.make(T.refs(1, 60)[0])[1]
    plugin = swm.skills.plugin(task)
    cid = T.case_id(T.refs(1, 60)[0])

    class Tr:
        def __init__(self, step, action, args, obs, ok=True):
            self.step, self.action, self.args, self.observation, self.ok = step, action, args, obs, ok
    use = {"ok": True, "_after": 3, "_writes": [{"action": "approve_case", "args": {"case_id": cid}, "obs": "{}"}]}
    still = Tr(4, "get_case_details", {"case_id": cid}, json.dumps({"case_id": cid, "status": "pending"}))
    done = Tr(4, "get_case_details", {"case_id": cid}, json.dumps({"case_id": cid, "status": "approved"}))
    other = Tr(4, "get_case_details", {"case_id": "C-1"}, json.dumps({"case_id": "C-1", "status": "pending"}))
    write = Tr(4, "deny_case", {"case_id": cid, "reason": "cap_exceeded"}, "{}")
    assert "shows otherwise" in plugin.contradiction(use, [None, None, None, still])
    assert plugin.contradiction(use, [None, None, None, done]) == ""
    assert plugin.contradiction(use, [None, None, None, other]) == ""          # another object
    assert plugin.contradiction(use, [None, None, None, write, still]) == ""   # after someone else's write
    assert plugin.contradiction({**use, "_writes": []}, [None, None, None, still]) == ""    # a read-only use


# ------------------------------------------------------------------------------- 6. one skill per unit (decision 4)
def test_one_active_skill_per_unit_and_supersession_only_after_the_ladder(run):
    swm = run["swm"]
    lib, kit = swm.skills.library, swm.skills.kit
    vs = lib.versions("gather_case")
    assert len(vs) >= 2                                                       # the skill grew thicker over the stream
    live = [r for r in vs if r.status != "retired"]
    assert len(live) == 1 and live[0].version == max(r.version for r in vs)   # one in service
    assert all(r.meta["superseded"]["by"] for r in vs if r.status == "retired")
    n_reads = [1 + len(r.meta["compiled"]["spec"]["reads"]) + len(r.meta["compiled"]["spec"]["consts"]) for r in vs]
    assert n_reads == sorted(n_reads) and n_reads[-1] > n_reads[0]            # each version thicker than the last
    groups = [unit_group(r) for r in lib.admitted()]
    assert len(groups) == len(set(groups)) == 4                               # gather + three decision writes
    # no model call was spent on a unit the compiled act skills cover
    st = swm.skills.auto.state
    covered = [c for k, c in st["candidates"].items() if k.startswith("tool:")]
    assert covered and all(c["stage"] in ("covered", "regrouped") for c in covered) and st["synth_calls"] == 0
    assert sum(1 for c in covered if c["stage"] == "covered") >= 3
    # a new version that has NOT passed the ladder supersedes nothing: the admitted one stays current and listed
    cur = lib.current("gather_case")
    cand = copy.deepcopy(next(c for c in kit.compiled_candidates() if c["kind"] == "gather"))
    cand["spec"]["consts"] = cand["spec"]["consts"][:-1]
    out = kit.propose_compiled(cand)
    assert out["ok"] and lib.get("gather_case", cur.version + 1).status == "candidate"
    assert lib.current("gather_case").record_id == cur.record_id
    task = run["dev"].make(T.refs(1, 70)[0])[1]
    plugin = swm.skills.plugin(task)
    plugin.tools(task)
    assert plugin._listed["gather_case"][0] == cur.version
    # ... and once it HAS passed the ladder it supersedes its predecessor -- also one that uses had made trusted
    # (which could otherwise never be replaced: a version that is not current gets no use). Control: without the
    # compiled-supersession mark the trusted version stays current.
    assert cur.status == "trusted"
    held = lib.get("gather_case", cur.version + 1)
    held.meta["supersedes_on_ladder"] = False
    lib.save(held, "control: no supersession on the ladder")
    kit.admit("gather_case", cur.version + 1)
    assert lib.get("gather_case", cur.version + 1).status == "admitted_L2"
    assert lib.current("gather_case").record_id == cur.record_id and lib.get("gather_case", cur.version).status == "trusted"
    cand["spec"]["consts"] = cand["spec"]["consts"][:-1]
    out = kit.propose_compiled(cand)
    assert out["ok"], out
    kit.admit("gather_case", cur.version + 2)
    new = lib.get("gather_case", cur.version + 2)
    old = lib.get("gather_case", cur.version)
    assert new.status == "admitted_L2" and lib.current("gather_case").record_id == new.record_id
    assert old.status == "retired" and old.meta["superseded"] == {"by": new.record_id, "was": "trusted"}
    assert not lib.status_errors(new)


def test_only_the_best_skill_of_a_unit_is_offered():
    from swm2.skills.record import Effect, SkillRecord

    def rec(name, status="admitted_L2", **meta):
        return SkillRecord(name=name, version=1, code="", status=status, meta=meta,
                           effects=[Effect("deny_case", write=True), Effect("get_case_details")])
    general = rec("act_deny_case", kind="act")
    special = rec("deny_standing", subfamily='reason="account_standing"')
    special2 = rec("deny_cap", subfamily='reason="cap_exceeded"')
    twin = rec("deny_standing_again", status="trusted", subfamily='reason="account_standing"')
    assert sorted(r.name for r in one_per_unit([special, special2])) == ["deny_cap", "deny_standing"]  # two sub-units
    assert [r.name for r in one_per_unit([special, twin])] == ["deny_standing_again"]         # one per sub-unit
    assert [r.name for r in one_per_unit([special, general, special2])] == ["act_deny_case"]  # the family skill


# ------------------------------------------------------------------------------- 7. clean no-skills control
def test_with_the_skills_component_off_no_admitted_skill_text_is_served(run, tmp_path):
    import shutil
    root = tmp_path / "copy"
    shutil.copytree(run["root"], root, symlinks=True)
    dev = run["dev"]
    env, task = dev.make(T.refs(1, 80)[0])

    def briefing(swm) -> str:
        return "\n".join(b for b in (p.brief(task) for p in swm.plugins(task, dev=dev, env=env)) if b)
    on = SWMv2.load(root, executor_llm=T.CaseExecutor(dev.policy), skills="auto")
    from swm2.skills.component import bind_system
    bind_system(on, dev, llm=TemplateSkillWriter())
    text_on = briefing(on)
    on.close()
    off = SWMv2.load(root, executor_llm=T.CaseExecutor(dev.policy), skills=None)
    text_off = briefing(off)
    tools_off = [t.name for p in off.plugins(task, dev=dev, env=env) for t in p.tools(task)]
    # the pull channel of the knowledge plugin does not reach them either
    kp = next(p for p in off.plugins(task, dev=dev, env=env) if getattr(p, "name", "") == "knowledge")
    hits = off.repo.view.search("gather case lookups act approve", kinds=["skill"], context=kp.retrieval_context)
    hits_plain = off.repo.view.search("gather case lookups act approve", kinds=["skill"])
    off.close()
    assert "gather_case" in text_on and "skill__gather_case" in text_on       # served where skills are on ...
    assert "gather_case" not in text_off and "act_approve_case" not in text_off and "skill" not in text_off.lower()
    assert not [t for t in tools_off if t.startswith("skill")]
    assert not hits and hits_plain                                            # ... the entries exist, and are hidden


# ------------------------------------------------------------------------------- 8. kill / restart, acceptance
def _worker(root: Path, *extra: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(TRACK / "src")}
    env.pop("SWM_SKILLS_AUTO_KILL_AT", None)
    return subprocess.run([sys.executable, str(WORKER), str(root), *extra], capture_output=True, text=True, env=env,
                          timeout=900)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("thick_ref") / "sys"
    p = _worker(root, "--n", "10")
    assert p.returncode == 0, p.stderr[-2000:]
    return {"root": root, "out": json.loads(p.stdout.strip().splitlines()[-1])}


@pytest.mark.parametrize("point,after", [("proposed", 2), ("validated", 2), ("candidate_settled", 6),
                                         ("job_done", 2), ("candidates_listed", 4)])
def test_kill_inside_the_compile_job_then_restart_is_exactly_once(tmp_path, reference, point, after):
    root = tmp_path / "sys"
    p = _worker(root, "--n", "10", "--kill-at", point, "--after", str(after))
    assert p.returncode == -signal.SIGKILL, (p.returncode, p.stderr[-800:])   # it really died inside the job
    assert json.loads((root / "ckpt" / "state.json").read_text())["n_episodes"] == after
    p = _worker(root, "--n", "10")
    assert p.returncode == 0, p.stderr[-2000:]
    out, ref = json.loads(p.stdout.strip().splitlines()[-1]), reference["out"]
    assert out["n_episodes"] == 10 and out["auto"]["jobs"] == {"done": 10, "pending": 0}
    # the same library as an uninterrupted run: the same versions, statuses and code -- none twice, none missing
    assert [r[:3] for r in out["records"]] == [r[:3] for r in ref["records"]]
    assert out["admitted"] == ref["admitted"] and len(out["admitted"]) == 4
    ids = [r[0] for r in out["records"]]
    assert len(ids) == len(set(ids))


def test_accept_skills_passes_on_the_thick_pipeline_system(run):
    p = subprocess.run([sys.executable, str(ACCEPT), "--root", str(run["root"]), "--allow-fake"],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(TRACK / "src")},
                       timeout=600)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-1500:])
