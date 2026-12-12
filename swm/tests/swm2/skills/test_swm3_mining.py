"""SWM3: discovery by sequence mining (mining.py), and the full path on the interpreter backend:

    observed traces -> mined candidate -> synthesised (fake model) -> validated under parameter variation ->
    admitted without touching a status field -> retrieved by a later agent (a new process) -> executed on an unseen
    instance -> independent read-back verification.

MECHANICS ONLY: scripted fake model, toy environments; nothing here is evidence that a skill was learned.
"""
from __future__ import annotations

import json
import shutil

from swm.agent import Task
from swm.llm import ChatResult, Usage
from swm2.runtime import run_task
from swm2.skills import discovery, lifecycle
from swm2.skills.capture import Trace, TraceStep, TraceStore
from swm2.skills.mining import collapse, compare, mine
from swm2.skills.plugin import SkillsPlugin
from swm2.skills.routing import select

from swm2_skills_toy import ToyAdapter, ToyEnv
from swm3_flow_toy import UNITS, FlowAdapter, FlowEnv, World, answer, flow_trace

SEND, GET, LIST = "W:tool:send_email|body,subject,to", "R:tool:get_message|id", "R:tool:list_contacts|"


def email_trace(ref: str, to: str, subject: str, body: str, *, noise_before=0, noise_between=0, noise_after=0,
                tid: str | None = None, fail_first: bool = False, success: bool = True) -> Trace:
    """An agent trace holding the planted procedure  send_email -> get_message(<the id it returned>)  with unrelated
    reads around and INSIDE it."""
    env = ToyEnv(ref)
    plan: list[tuple[str, dict]] = [("list_contacts", {})] * noise_before
    if fail_first:
        plan.append(("send_email", {"to": "nobody", "subject": subject, "body": body}))     # a failed manual attempt
    plan.append(("send_email", {"to": to, "subject": subject, "body": body}))
    plan += [("list_contacts", {})] * noise_between
    plan.append(("get_message", {"id": None}))
    plan += [("list_contacts", {})] * noise_after
    steps, mid = [], None
    for i, (a, x) in enumerate(plan):
        if a == "get_message":
            x = {"id": mid}
        ok, obs = env.execute(a, x)
        if a == "send_email" and ok:
            mid = json.loads(obs)["id"]
        steps.append(TraceStep(i, a, x, ok, obs))
    return Trace(tid or f"mine/{ref}", "toy", ref, f"Email {to} with subject '{subject}' and body '{body}'", steps,
                 {"success": success}, "test")


def planted() -> list[Trace]:
    return [
        email_trace("toy.t1", "ann@a.example", "Renewal", "Your plan renews soon.", noise_before=1),
        email_trace("toy.t2", "cy@c.example", "Upgrade", "An upgrade is available.", noise_between=1, fail_first=True),
        email_trace("toy.t3", "di@d.example", "Welcome", "Welcome aboard.", noise_between=2, noise_after=1),
        email_trace("toy.t4", "ed@e.example", "Greetings", "Hello.", noise_before=2, noise_between=1),
        # the same procedure in an episode that FAILED: never support for a pattern
        email_trace("toy.t1", "bob@b.example", "Later", "See you later.", tid="mine/failed", success=False),
        # an unrelated one-off
        Trace("mine/oneoff", "toy", "toy.t2", "Delete everything", [TraceStep(0, "list_contacts", {}, True, "{}"),
                                                                   TraceStep(1, "delete_all", {}, True, "{}")],
              {"success": True}, "test"),
    ]


def test_mining_finds_the_planted_recurring_subsequence_and_parameterises_it():
    ad = ToyAdapter()
    pats = mine(planted(), ad)
    top = pats[0]
    assert top.sigs == (SEND, GET) and top.cohesive and top.closed
    assert top.support == ["mine/toy.t1", "mine/toy.t2", "mine/toy.t3", "mine/toy.t4"]     # not the failed episode
    assert top.gapped                                              # found THROUGH the unrelated reads in between
    by = {o["trace_id"]: o["steps"] for o in top.occurrences}
    assert by["mine/toy.t1"] == [1, 2] and by["mine/toy.t3"] == [0, 3] and by["mine/toy.t2"] == [1, 3]
    # variable arguments: what differs between the occurrences is a parameter; the id is value flow, not a parameter
    assert sorted(p["name"] for p in top.params) == ["body", "subject", "to"]
    assert {p["name"]: p["slots"] for p in top.params}["to"] == [[0, "args.to"]]
    assert sorted(p["examples"][0] for p in top.params) == ["Renewal", "Your plan renews soon.", "ann@a.example"]
    assert top.flows == [{"pos": 1, "path": "args.id", "from_pos": 0}] and top.consts == []
    assert top.prerequisites == []                                 # starts with its write; nothing outside feeds it
    assert top.state_change["writes"] == [SEND] and "id" in top.state_change["returns"]
    # usefulness = frequency x actions saved x failure-proneness of the manual sequence
    parts = top.score_parts
    assert parts["frequency"] == 4 and parts["actions_saved"] == 1
    assert parts["failure_proneness"] == round(1 + 1 / 11, 4)       # 1 failed send among the 11 attempts of its steps
    assert top.score == round(4 * 1 * (1 + 1 / 11), 4)
    assert top.unit_ids()[:1] == ["mine/toy.t1#1"]
    # only recurring patterns: the one-off delete is not a pattern, at any rank
    assert all("delete_all" not in " ".join(m.sigs) for m in pats)
    assert all(len(m.support) >= 2 and len(m.sigs) >= 2 for m in pats)
    assert mine(planted(), ad, min_support=5) == []
    # a constant argument is recognised as such; a value read outside the pattern is a prerequisite
    same = [email_trace(r, t, "Notice", f"Hello {t}", noise_between=i) for i, (r, t) in enumerate(
        [("toy.t1", "ann@a.example"), ("toy.t2", "cy@c.example"), ("toy.t3", "di@d.example")])]
    top2 = mine(same, ad)[0]
    assert top2.consts == [{"pos": 0, "path": "args.subject", "value": "Notice"}]
    assert sorted(p["name"] for p in top2.params) == ["body", "to"]
    # discovery.mine_sequences is the additive entry point; effect units are unchanged next to it
    assert [m.pattern_id for m in discovery.mine_sequences(planted(), ad)] == [m.pattern_id for m in pats]
    units = discovery.discover(planted(), ad)
    assert sorted({u.key for u in units}) == ["tool:delete_all|", "tool:send_email|body,subject,to"]


def test_near_duplicate_candidates_collapse():
    ad = ToyAdapter()
    raw = mine(planted(), ad, suppress=False)
    kept = mine(planted(), ad)
    with_send = [m for m in raw if SEND in m.sigs]
    assert len(with_send) >= 3                                     # (send, get), (list, send), (send, list), ...
    assert [m.sigs for m in kept if SEND in m.sigs] == [(SEND, GET)]
    survivor = next(m for m in kept if m.sigs == (SEND, GET))
    assert set(survivor.absorbed) == {m.pattern_id for m in with_send} - {survivor.pattern_id}
    assert len(kept) < len(raw) and {m.pattern_id for m in kept} <= {m.pattern_id for m in raw}
    # collapsing is idempotent, and patterns with different writes are never merged
    assert [m.pattern_id for m in collapse(list(kept))] == [m.pattern_id for m in kept]
    flow = mine([flow_trace(r) for r in ("flow.t1", "flow.t2", "flow.t3")], FlowAdapter())
    one_write = [m for m in flow if m.n_writes == 1 and m.cohesive]
    assert sorted(m.state_change["writes"][0].split("|")[0] for m in one_write) == [
        "W:tool:approve", "W:tool:publish", "W:tool:touch", "W:tool:unlock"]
    pub = next(m for m in one_write if "publish" in m.state_change["writes"][0])
    assert [s.split("|")[0] for s in pub.sigs] == ["R:tool:get_record", "W:tool:publish", "R:tool:get_record"]
    assert {p["name"]: len(p["slots"]) for p in pub.params} == {"id": 3, "channel": 1}      # ONE id parameter
    assert pub.state_change["changed_fields"] == ["channel", "status"] and pub.absorbed
    assert pub.prerequisites == ["tool:get_record must answer (the pattern starts with this read)"]


def test_comparison_with_effect_unit_discovery():
    traces = [flow_trace(r) for r in ("flow.t1", "flow.t2", "flow.t3")]
    rep = compare(traces, FlowAdapter())
    assert rep["traces"] == 3 and rep["effect_units"]["units"] == 12 and rep["effect_units"]["unit_keys"] == 4
    assert rep["effect_units"]["families_min_support"] == 4
    m = rep["mining"]
    assert m["patterns_before_suppression"] > m["patterns_after_suppression"] == m["cohesive"] + (
        m["patterns_after_suppression"] - m["cohesive"])
    assert m["collapsed"] == m["patterns_before_suppression"] - m["patterns_after_suppression"]
    assert m["cohesive"] == 4 and m["with_parameters"] == m["patterns_after_suppression"]
    assert rep["overlap"] == {"family_write_ids": 4, "covered_by_a_mined_pattern": 4,
                              "mined_write_ids_without_family": 0}
    # an effect unit of these traces is the bare write (no observation supplied its values); the mined pattern
    # also holds the read before it and the read-back after it
    assert rep["effect_units"]["mean_slice_len"] == 1.0 and m["mean_len"] > 1.0


class ScriptedExecutor:
    def __init__(self, tool: str, args: dict):
        self.turns = [[(tool, args)], "done"]

    def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw):
        t = self.turns.pop(0)
        u = Usage(prompt_tokens=1, completion_tokens=1, calls=1)
        if isinstance(t, str):
            return ChatResult(t, "", u, {"choices": [{"message": {"content": t}}]})
        tcs = [{"id": "c0", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in t]
        return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, tcs)


def test_end_to_end_mined_to_executed_on_the_interpreter_backend(tmp_path):
    # ------------------------------------------------------------------ process 1: observe, mine, learn
    w = World(tmp_path / "sys", "interp")
    assert len(w.traces.all()) == 3 and w.lib.records() == []
    src, _step, replay = UNITS["publish_record"]
    kit = w.kit([answer("publish_record", src, replay)])
    mined = kit.mined(k=20)
    pat = next(m for m in mined if m.cohesive and m.state_change["writes"] == ["W:tool:publish|channel,id"])
    assert pat.support == ["flowrun/flow.t1", "flowrun/flow.t2", "flowrun/flow.t3"]
    assert sorted(p["name"] for p in pat.params) == ["channel", "id"]
    out = kit.synthesize_mined(pat.pattern_id)                     # the code enters ONLY as a logged model output
    assert out["ok"] and out["pattern"] == pat.pattern_id, out
    name = out["name"]
    cand = w.lib.current(name)
    assert cand.status == "candidate" and cand.meta["mined_pattern"] == pat.pattern_id
    assert cand.meta["mined"]["params"] == ["id", "channel"] or sorted(cand.meta["mined"]["params"]) == ["channel",
                                                                                                         "id"]
    assert cand.provenance.origin == "fake" and cand.provenance.llm_call_ids
    assert pat.pattern_id in cand.history[0]["reason"] and cand.history[0]["view_from"] == "DISCOVERED"
    assert kit.synthesize_mined("mp-nope")["ok"] is False
    # validated: S, L1 on the source instance, L2 on the two others -- with every parameter varied
    res = kit.admit(name)
    assert res["status"] == "admitted_L2", res
    rec = w.lib.current(name)
    assert rec.l2_instances_passed() == {"flow.t2", "flow.t3"} and rec.meta["validated_backend"] == "interp"
    assert rec.meta["params_confirmed"] == ["channel", "record_id"] and rec.meta["pinned_params"] == {}
    assert all("perturbation" in d for d in rec.meta["param_detail"].values())
    values = {(c.args["record_id"], c.args["channel"]) for c in rec.regression_cases}
    assert values == {("rec_b1", "news"), ("rec_b2", "sales"), ("rec_b3", "legal")}  # three distinct argument sets
    # admitted through the library API only: the status is what the recorded transitions say
    assert [(e["from"], e["to"], e["reason_code"]) for e in rec.history if e["kind"] == "transition"] == [
        (None, "candidate", "PROPOSED"), ("candidate", "admitted_L1", "ADMIT_L1"),
        ("admitted_L1", "admitted_L2", "ADMIT_L2")]
    assert lifecycle.verify_history(rec) == [] and w.lib.status_errors(rec) == []
    assert rec.contract["pre"] and rec.contract["post"] and rec.contract["provenance"]["backend"] == "interp"
    digest = rec.full_digest
    shutil.copytree(tmp_path / "sys", tmp_path / "later")
    del w, kit, rec

    # ------------------------------------------------------------------ process 2: a later agent, an unseen instance
    w2 = World(tmp_path / "later", "interp")
    task = Task(id="flow.p", instruction="Publish record rec_p7 to channel press.")
    assert [r.name for r in select(w2.lib, "publish an approved record to a channel", 3)][:1] == [name]   # retrieved
    plugin = SkillsPlugin(w2.lib, w2.ad, run_id="later_agent", backend="interp")
    specs = plugin.tools(task)
    assert [s.name for s in specs] == ["skill__" + name] and "admitted_L2" in specs[0].description
    assert w2.lib.current(name).full_digest == digest
    assert "rec_p7" not in json.dumps([c.args for c in w2.lib.current(name).regression_cases])           # unseen
    env = FlowEnv("flow.p")
    ep, _ctx = run_task(ScriptedExecutor("skill__" + name, {"record_id": "rec_p7", "channel": "press"}), env, task,
                        [plugin], env_name="flow")
    use = plugin.uses[-1]
    assert use["ok"] and use["backend"] == "interp" and use["route"] == "execute"
    assert use["pre_check"]["allow"] and use["post"] == "TRUE" and use["readbacks_hold"] is True
    assert [t.source for t in ep.transitions].count(f"skill:{name}") == 4           # dry-run read + read, write, read
    # independent read-back: not the skill's word, not the plugin's -- the environment's own read, issued here
    ok, obs = env.execute("get_record", {"id": "rec_p7"})
    assert ok and json.loads(obs)["status"] == "published" and json.loads(obs)["channel"] == "press"
    # ... and the adapter's read-back probe, run by the parent through the agent's own action
    (probe,) = w2.ad.readback_probes("publish", {"id": "rec_p7", "channel": "press"}, "")
    assert probe.run(env.execute)["holds"] is True
    (settled,) = plugin.settle(episode_ok=True)
    assert settled.uses_ok == 1 and settled.evidence[-1].level == "L3" and settled.evidence[-1].detail["post"] == "TRUE"
