"""PT (2026-12-05): CAM's own conversation continued (``plan_continuation``) and the credential reference kept.

Measured on live run 18's last state (its checkpoint, the real backbone): from CAM's rebuilt prompt the backbone wrote
a write or setup step first in about 1 of 24 samples - its reasoning said "register on HN now", its call was the
lookup it needed first (account.list); when its own turn was continued with the environment's full results, 12 of 16
continuations filled or opened the sign-up form. In 18 live runs CAM called account.list 47 times and browser.fill /
browser.click never: the identity line listed its accounts without the credential reference and its own-records line
cut the result at 160 characters, so each lookup was lost by the next decision.

These tests drive the real agent (tiny backbone, the native format through a template stub that shows the messages)
through propose -> evaluate -> select -> record_result.
"""
from __future__ import annotations

import json
import tempfile
import types

from cam_live.agent import PROV_PLAN, CamLiveAgent
from cam_live.contracts import (ActionResult, Cost, Level, Limits, Modality, Observation, Provenance, SimClock,
                                TaskSpec, ToolDescriptor, Trust)
from int_helpers import agent_config


def _tools(include_post: bool = True, walker: bool = False):
    obj = lambda **p: {"type": "object", "properties": p, "required": list(p)[:1]}           # noqa: E731
    out = [ToolDescriptor("api.read_page", Modality.API, "Read a page.", obj(url={"type": "string"}),
                          Level.PRIMITIVE, "http.read", "external_read", Cost(seconds=1.0)),
           ToolDescriptor("api.fill", Modality.API, "Type text into a field of the current page.",
                          obj(field={"type": "string"}, text={"type": "string"}), Level.PRIMITIVE, "browser.write",
                          "local", Cost(seconds=1.0)),
           ToolDescriptor("internal.t0", Modality.INTERNAL, "Internal tool.", obj(text={"type": "string"}),
                          Level.PRIMITIVE, "", "none", Cost(seconds=0.1))]
    if include_post:
        out.append(ToolDescriptor("api.post", Modality.API, "Submit the current form.", obj(form={"type": "string"}),
                                  Level.PRIMITIVE, "browser.write", "external_write", Cost(seconds=1.0)))
    if walker:                                  # enumerable arguments: the schema walker offers its own candidates
        out.append(ToolDescriptor("internal.mark", Modality.INTERNAL, "Mark.",
                                  obj(mode={"type": "string", "enum": ["a", "b"]}), Level.PRIMITIVE, "", "none",
                                  Cost(seconds=0.1)))
    return out


def _call(op, **args):
    ps = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={op}>\n{ps}</function>\n</tool_call>"


#: what the stub backbone writes, by the number of its own turns already in the conversation
TURNS = {0: "I need my credential first.\n" + _call("api.read_page", url="https://example.org/accounts"),
         1: "Now the sign-up form.\n" + _call("api.fill", field="username", text="cam")
            + "\n" + _call("api.fill", field="password", text="secret:acct.example.org.1"),
         2: "Submit it.\n" + _call("api.post", form="signup"),
         3: "Done.\n" + _call("internal.t0", text="registered")}


def _agent(tmp_path, **kw):
    task = TaskSpec(objective_id="obj_pt", objective="Do the thing.", success={"metric": "m", "target": 1},
                    interfaces=["api", "internal"], limits=Limits(duration_s=7200.0, max_decisions=60),
                    mode="staging")
    a = dict(use_backbone=True, planner=False, proposer_max_new_tokens=8, plan_commitment=True,
             plan_continuation=True, proposer_operator_msgs=4)
    a.update(kw)
    agent = CamLiveAgent(agent_config(**a), tempfile.mkdtemp(dir=str(tmp_path)), clock=SimClock(start=1000.0),
                         task=task)
    seen = []                                                  # every prompt the backbone was given (messages)
    agent.proposer._native_ready = lambda: True
    agent.model.backbone.tok = types.SimpleNamespace(chat_template="<tool_call><function=")   # Ornith's call style
    agent.proposer._apply_template = lambda msgs, tools, thinking: "MSGS " + json.dumps(msgs)

    def generate(prompts, **gkw):
        msgs = json.loads(prompts[0][5:])
        seen.append(msgs)
        own = sum(1 for m in msgs if m["role"] == "assistant" and m.get("content"))
        n = int(gkw.get("num_return_sequences", 1) or 1)
        return [[TURNS[min(own, 3)]] * n for _ in prompts]
    agent.model.generate = generate
    agent.ingest([Observation(obs_id="obs_1", ts=agent.clock.now(), kind="metric", text="nothing yet")])
    return agent, seen


def _result(agent, d, ok=True, detail="", text=""):
    t0 = agent.clock.now()
    agent.clock.advance(5.0)
    obs = [Observation(obs_id=f"obs_r{agent.n_decisions}", ts=t0, kind="tool_result", text=text)] if text else []
    return ActionResult(action_id=d.chosen.action_id, status="ok" if ok else "failed",
                        failure_class="none" if ok else "wrong_site_assumption", failure_detail=detail,
                        started=t0, ended=t0 + 1.0, observations=obs)


def _choose(agent, cands, op, backbone=True):
    """A decision forced onto one candidate (the only evaluation given)."""
    pick = [c for c in cands if c.operation == op and ("backbone" in c.provenance.split("+")) == backbone]
    assert pick, [c.operation + ":" + c.provenance for c in cands]
    return agent.select([e for e in agent.evaluate(cands) if e.action.action_id == pick[0].action_id])


def _thread_of(msgs):
    """The continued part of a prompt: the messages after the observation (the last real user turn)."""
    last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    return msgs[last_user + 1:]


def test_the_backbone_continues_its_own_conversation_with_the_results_it_asked_for(tmp_path):
    agent, seen = _agent(tmp_path)
    tools = _tools()
    try:
        d0 = _choose(agent, agent.propose(tools, 12), "api.read_page")
        assert d0.diagnostics["thread"] == {"turn": 1, "from_decision": d0.decision_id, "calls": ["api.read_page"]}
        assert _thread_of(seen[-1]) == []                      # the first prompt is the rebuilt one
        agent.record_result(d0, _result(agent, d0, text="acct_1 example.org [credential_created]; credential "
                                                          "secret:acct.example.org.1"))
        # decision 1: the same conversation, CAM's own turn and the full result, then the backbone writes the fill
        cands = agent.propose(tools, 12)
        th = _thread_of(seen[-1])
        assert [m["role"] for m in th] == ["assistant", "tool"]
        assert th[0]["content"] == "I need my credential first."
        assert th[0]["tool_calls"][0]["function"] == {"name": "api.read_page",
                                                      "arguments": {"url": "https://example.org/accounts"}}
        assert th[1]["content"].startswith("status: ok | returned: observation obs_r")
        assert "credential secret:acct.example.org.1" in th[1]["content"]          # not cut at 160 characters
        assert seen[-1][:-2] == seen[0]                        # the conversation it continues is the first prompt
        d1 = _choose(agent, cands, "api.fill")
        assert d1.diagnostics["thread"]["turn"] == 2 and agent.counters["thread_continuations"] == 1
        assert [s.operation for s in agent.plan["steps"]] == ["api.fill"]     # the rest of the turn: committed
        agent.record_result(d1, _result(agent, d1, text="typed"))
        d2 = agent.select(agent.evaluate(agent.propose(tools, 12)))           # the committed step, no generation
        assert PROV_PLAN in d2.chosen.provenance.split("+") and len(seen) == 2
        agent.record_result(d2, _result(agent, d2, text="typed"))
        # decision 3: both responses of the second turn are in the conversation; the backbone submits
        cands = agent.propose(tools, 12)
        th = _thread_of(seen[-1])
        assert [m["role"] for m in th] == ["assistant", "tool", "assistant", "tool", "tool"]
        assert th[2]["content"] == "Now the sign-up form." and len(th[2]["tool_calls"]) == 2
        d3 = _choose(agent, cands, "api.post")
        assert d3.diagnostics["thread"]["turn"] == 3
        assert agent.counters["threads_started"] == 1
    finally:
        agent.close()


def test_a_step_that_fails_is_answered_with_the_failure_and_the_rest_with_why_it_did_not_run(tmp_path):
    agent, seen = _agent(tmp_path)
    tools = _tools()
    try:
        d0 = _choose(agent, agent.propose(tools, 12), "api.read_page")
        agent.record_result(d0, _result(agent, d0, text="credential secret:acct.example.org.1"))
        d1 = _choose(agent, agent.propose(tools, 12), "api.fill")
        agent.record_result(d1, _result(agent, d1, ok=False, detail="no field named username on this page"))
        assert agent.plan is None and agent.thread is not None
        agent.propose(tools, 12)                               # continues: the backbone sees what went wrong
        th = _thread_of(seen[-1])
        assert th[3]["content"] == "status: failed (wrong_site_assumption: no field named username on this page)"
        assert th[4]["content"].startswith("not executed: api.fill ended failed (no field named username")
    finally:
        agent.close()


def test_a_call_cam_selects_itself_is_a_turn_of_the_conversation(tmp_path):
    """Live run 19: CAM's exploration (a schema-walker candidate) ended 10 of 16 continued conversations after 1-3
    turns. Its call and response are now a turn of the conversation, and the backbone continues after it."""
    tools = _tools(walker=True)
    agent, seen = _agent(tmp_path)
    try:
        d0 = _choose(agent, agent.propose(tools, 12), "api.read_page")
        agent.record_result(d0, _result(agent, d0, text="credential secret:acct.example.org.1"))
        cands = agent.propose(tools, 12)
        assert _thread_of(seen[-1])                            # it was offered the continued conversation
        other = [c for c in cands if "backbone" not in c.provenance.split("+")]
        d1 = agent.select([e for e in agent.evaluate(cands) if e.action.action_id == other[0].action_id])
        assert agent.thread is not None and agent.counters["thread_cam_turns"] == 1
        assert d1.diagnostics["thread"] == {"turn": 2, "from_decision": d0.decision_id,
                                            "calls": [other[0].operation], "by": "cam"}
        assert agent.plan is None                              # the backbone's unexecuted turn is not committed
        agent.record_result(d1, _result(agent, d1, text="marked"))
        cands = agent.propose(tools, 12)
        th = _thread_of(seen[-1])
        assert [m["role"] for m in th] == ["assistant", "tool", "assistant", "tool"]
        assert th[0]["content"] == "I need my credential first."   # the backbone's own turn, unchanged
        assert th[2]["content"] == "" and th[2]["tool_calls"][0]["function"]["name"] == other[0].operation
        assert th[3]["content"].startswith("status: ok | returned: observation obs_r")
        assert th[3]["content"].endswith(": marked")
        assert "credential secret:acct.example.org.1" in th[1]["content"]
        d2 = _choose(agent, cands, "api.fill")                 # the backbone continues after CAM's call
        assert d2.diagnostics["thread"]["turn"] == 3 and agent.counters["threads_started"] == 1
    finally:
        agent.close()


def test_the_newest_backbone_turn_keeps_its_reasoning_after_cams_call(tmp_path):
    agent, _ = _agent(tmp_path)
    try:
        call = {"operation": "api.read_page", "arguments": {"url": "u"}}
        agent.thread = {"turns": [
            {"reasoning": "old plan", "content": "a", "calls": [call], "responses": ["r" * 900], "end": ""},
            {"reasoning": "register on the site now", "content": "b", "calls": [call], "responses": ["s" * 900],
             "end": ""},
            {"reasoning": "", "content": "", "calls": [call], "responses": ["t" * 900], "end": "", "by": "cam"}]}
        r0 = agent._render_thread(0)
        assert [t["reasoning"] for t in r0] == ["", "register on the site now", ""]
        assert [len(t["responses"][0]) for t in r0] == [600, 900, 900]   # full from the backbone's newest turn on
        assert all(t["reasoning"] == "" for t in agent._render_thread(1))
    finally:
        agent.thread = None
        agent.close()


def test_the_thread_ends_on_an_operator_message_or_its_turn_limit(tmp_path):
    tools = _tools(walker=True)
    agent, seen = _agent(tmp_path)
    try:                                                       # an operator message arrives
        d0 = _choose(agent, agent.propose(tools, 12), "api.read_page")
        agent.record_result(d0, _result(agent, d0, text="r"))
        agent.ingest([Observation(obs_id="obs_op", ts=agent.clock.now(), kind="event", text="operator: hello",
                                  provenance=Provenance(source="operator", trust=Trust.OPERATOR))])
        assert agent.operator_msgs
        agent.propose(tools, 12)
        assert _thread_of(seen[-1]) == [] and "operator message" in agent.last["thread_end"]
    finally:
        agent.close()
    agent, seen = _agent(tmp_path, plan_thread_turns=1)
    try:                                                       # the turn limit
        d0 = _choose(agent, agent.propose(tools, 12), "api.read_page")
        agent.record_result(d0, _result(agent, d0, text="r"))
        agent.propose(tools, 12)
        assert _thread_of(seen[-1]) == [] and "1 turns" in agent.last["thread_end"]
    finally:
        agent.close()


def test_off_means_every_decision_reads_a_rebuilt_prompt(tmp_path):
    agent, seen = _agent(tmp_path, plan_continuation=False)
    tools = _tools()
    try:
        d0 = _choose(agent, agent.propose(tools, 12), "api.read_page")
        agent.record_result(d0, _result(agent, d0, text="r"))
        agent.propose(tools, 12)
        assert agent.thread is None and all(_thread_of(m) == [] for m in seen)
        assert "thread" not in d0.diagnostics
    finally:
        agent.close()


def test_the_identity_line_keeps_each_accounts_credential_reference(tmp_path):
    t = TaskSpec(objective_id="o", objective="x", interfaces=["api", "internal"], mode="staging",
                 resources={"identity": {"name": "Cam Brown", "email": "camlive@agentmail.to"},
                            "authorized_tools": ["account.*", "web.*"]})
    a = CamLiveAgent(agent_config(seed=0, id_salt="id", proposer_identity=True), tempfile.mkdtemp(dir=str(tmp_path)),
                     clock=SimClock(), task=t)
    try:
        rows = [{"account_id": "acct_1", "host": "news.ycombinator.com", "status": "credential_created",
                 "credential_ref": "secret:acct.news.ycombinator.com.1"},
                {"account_id": "acct_2", "host": "codeberg.org", "username": "cambrown", "status": "active",
                 "credential_ref": "secret:acct.codeberg.org.1"}]
        a._note_obs(Observation(obs_id="obs_acc", ts=1.0, kind="tool_result", text="account.list: 2 account(s)",
                                data={"accounts": rows}, provenance=Provenance(source="accounts", trust=Trust.SELF)))
        d = a._digest()
        assert ("Your accounts: news.ycombinator.com (credential_created; credential "
                "secret:acct.news.ycombinator.com.1); codeberg.org as cambrown (active; credential "
                "secret:acct.codeberg.org.1).") in d
        b = CamLiveAgent(agent_config(seed=0, id_salt="id", proposer_identity=True),
                         tempfile.mkdtemp(dir=str(tmp_path)), clock=SimClock(), task=t)
        try:                                                   # carried with the agent's state
            b._load_json_state(a._json_state())
            assert "credential secret:acct.codeberg.org.1" in b._digest()
        finally:
            b.close()
    finally:
        a.close()


def test_the_identity_line_guides_credential_use_deploy_and_blockers(tmp_path):
    """PT (2026-12-06, live run 20): the password fills were refused for a literal in the credential field (d070/d071),
    pages 404ed because they were drafted but never submitted, and the HN/Reddit human-verification blocker was never
    recorded so CAM retried it. The identity line now states each, so CAM reads them every decision."""
    t = TaskSpec(objective_id="o", objective="x", interfaces=["api", "internal", "structured_browser"], mode="staging",
                 resources={"identity": {"name": "Cam Brown", "email": "camlive@agentmail.to"},
                            "authorized_tools": ["account.*", "publish.*", "browser.*"],
                            "owned_sites": [{"name": "cam-site", "base_url": "http://site.example/"}]})
    a = CamLiveAgent(agent_config(seed=0, id_salt="id", proposer_identity=True), tempfile.mkdtemp(dir=str(tmp_path)),
                     clock=SimClock(), task=t)
    try:
        d = a._digest()
        # fix 1: a credential is typed by reference, never a literal password
        assert "browser.fill (the 'secret' argument" in d and "never type out a literal password" in d
        # fix 3: a blocked registration is recorded and not retried
        assert "account.update (status verification_pending or failed" in d
        assert "rather than repeating the blocked step" in d
        # fix 2: a page is public only after publish.submit; the sandbox is not served
        assert "publish.submit deploys it to your site at http://site.example/" in d
        assert "sandbox.* are your private scratch space and are not served" in d
    finally:
        a.close()
