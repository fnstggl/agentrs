"""R3P (swm2.synth.live): the live suite, the gate, split exploration, the guard and the change-point scan.
Programs here are written by the test and run by a test runner in-process; the live arm runs proposals in the
sandbox only (``execbox``)."""
from __future__ import annotations

import json
import types

import copy
import re

from swm2.synth import live as sl
from swm2.synth import loop as L
from swm2.synth import suite as S


def runner(src, requests):
    env: dict = {}
    exec(src, env)  # noqa: S102 -- test-authored programs
    out = []
    for r in requests:
        try:
            out.append({"out": env["decide"](r)})
        except Exception as e:  # noqa: BLE001
            out.append({"err": str(e)})
    return out


def prog(limit: int, reason: str = "over_limit") -> str:
    return (f"LIMIT = {limit}\n"
            "def decide(request):\n"
            "    c = next(x['result'] for x in request['lookups'] if x['tool'] == 'get_case_details')\n"
            "    if c['amount'] > LIMIT:\n"
            f"        return {{'tool': 'escalate_case', 'args': {{'case_id': c['case_id'], 'reason': '{reason}'}}}}\n"
            "    return {'tool': 'approve_case', 'args': {'case_id': c['case_id']}}\n")


def is_read(name, args):
    return name.startswith(("get_", "read_"))


def trans(i: int, amount: int, decision: str, reason: str | None = None, doc: bool = False):
    cid = f"CASE-{1000 + i}"
    t = []
    if doc:
        t.append({"action": "read_docs", "args": {"doc": "policy", "section": "cards"}, "ok": True,
                  "observation": "Card payments above 500 are escalated with reason over_limit. " * 8})
    t.append({"action": "get_case_details", "args": {"case_id": cid}, "ok": True,
              "observation": json.dumps({"case_id": cid, "amount": amount, "account_id": f"ACC-{2000 + i}"})})
    args = {"case_id": cid, **({"reason": reason} if reason else {})}
    t.append({"action": decision, "args": args, "ok": True, "observation": "ok"})
    t.append({"action": "finish", "args": {}, "ok": True, "observation": "done"})
    return f"Current timestamp: {i}\nPlease handle case {cid}.", t


def truth(amount: int, limit: int):
    return ("escalate_case", "over_limit") if amount > limit else ("approve_case", None)


def feed(st, i, amount, limit, chat=None, wrong=False):
    d, r = truth(amount, limit)
    if wrong:
        d, r = ("approve_case", None) if d == "escalate_case" else ("escalate_case", "over_limit")
    ins, t = trans(i, amount, d, r, doc=i == 0)
    return sl.after_episode(st, instruction=ins, transitions=t, score=0.0 if wrong else 1.0, is_read=is_read,
                            chat=chat, runner=runner)


def state(**opts):
    return sl.state_of({}, **opts)


def test_suite_holds_graded_cases_and_nothing_of_the_grader():
    st = state()
    feed(st, 0, 300, 650)
    feed(st, 1, 900, 650, wrong=True)
    assert len(st["eps"]) == 2 and len(st["docs"]) == 1
    assert set(st["eps"][0]) == {"t", "text_full", "reads", "calls_full", "parts", "score"}
    ins, t = trans(2, 800, "approve_case")
    bad = S.canon({"tool": "escalate_case", "args": {"case_id": "CASE-1002", "reason_code": "x"}})
    sl.after_episode(st, instruction=ins, transitions=t, score=0.0, is_read=is_read, chat=None, runner=runner,
                     rejected=bad)   # a call the environment rejected is a known-wrong decision of that case
    assert bad in sl.segment_cases(st)[2]["bad"]
    st["eps"].pop()
    assert "timestamp" not in st["eps"][0]["text_full"].lower()
    cases = sl.segment_cases(st)
    assert [len(c["ok"]) for c in cases] == [1, 0] and [len(c["bad"]) for c in cases] == [0, 1]
    assert not any(k in json.dumps(cases) for k in ("category", "hidden", "verifier"))
    sig = sl.signature(cases[0]["ok"][0], cases[0]["request"])
    assert sig == json.dumps([["approve_case", {}]]) and sl.support(st, sig) == 1   # ids are not part of it


def _req(amount=700):
    return {"text": "Please handle case CASE-1.", "lookups": [
        {"tool": "get_case_details", "args": {"case_id": "CASE-1"}, "result": {"case_id": "CASE-1", "amount": amount}}]}


def _canon(tool, **args):
    return S.canon({"tool": tool, "args": {"case_id": "CASE-1", **args}})


def test_gate_unanimous_needs_cases_and_a_supporting_full_score():
    st = state()
    esc, app = _canon("escalate_case", reason="over_limit"), _canon("approve_case")
    st["eps"] = [{}] * 39
    d = sl.choose(st, [esc] * 5, app, _req(), serving=True)
    assert d["source"] == "model" and d["why"] == "gate_n" and d["decision"] is None   # early: the plain agent
    st["eps"] = [{}] * 40
    d = sl.choose(st, [esc] * 5, app, _req(), serving=True)
    assert d["source"] == "program-unanimous-trial" and d["decision"] == esc   # serving: the experiment
    d = sl.choose(st, [esc] * 5, app, _req(), serving=False)
    assert d["source"] == "model" and d["why"] == "gate_support"                # test: no override without support
    st["sig_ok"] = {sl.signature(esc, _req()): 1}
    for serving in (True, False):
        d = sl.choose(st, [esc] * 5, app, _req(), serving=serving)
        assert d["source"] == "program-unanimous" and d["decision"] == esc and d["agreement"] == 1.0
    assert sl.choose(st, [esc] * 2, app, _req(), serving=True)["why"] == "no_ensemble"
    assert sl.choose(st, [esc, None, None, None, esc], app, _req(), serving=True)["why"] == "program_error"


def test_split_is_exploration_in_serving_and_plurality_at_test():
    st = state()
    a, b, c = _canon("approve_case"), _canon("escalate_case", reason="over_limit"), _canon("deny_case", reason="x")
    st["eps"] = [{}] * 19
    assert sl.choose(st, [a, a, a, b, b], a, _req(), serving=True)["source"] == "model"
    st["eps"] = [{}] * 25   # early: the executor's own decision when a surviving program proposes it
    d = sl.choose(st, [a, a, a, b, b], b, _req(), serving=True)
    assert (d["source"], d["decision"], d["why"]) == ("program-split", b, "split_model_choice")
    d = sl.choose(st, [a, a, a, b, b], c, _req(), serving=True)   # ... otherwise a program proposal is tried
    assert d["decision"] == a and d["why"] == "split_explore" and d["low_conf"]
    assert sl.choose(st, [a, a, a, b, b], c, _req(), serving=False)["source"] == "model"   # test below the gate
    st["eps"] = [{}] * 60
    d = sl.choose(st, [a, a, a, b, c], c, _req(), serving=True)   # 3*2 = 6 refutations expected against 4
    assert d["decision"] == a
    d = sl.choose(st, [a, a, b, b, c], b, _req(), serving=False)
    assert (d["source"], d["decision"], d["low_conf"]) == ("program-split", b, True)
    assert d["decision"] in (a, b, c)   # never a decision no surviving program proposes


class Ctx:
    def __init__(self, transitions):
        self.transitions = [types.SimpleNamespace(action=t["action"], args=t["args"], ok=t["ok"],
                                                  observation=t["observation"]) for t in transitions]
        self.sources = []

    def execute(self, action, args, source="llm"):
        obs = json.dumps({"account_id": args.get("account_id"), "standing": "good"}) if action.startswith("get_") else "ok"
        self.transitions.append(types.SimpleNamespace(action=action, args=args, ok=True, observation=obs))
        self.sources.append((action, source))
        return True, obs


SCHEMAS = [{"function": {"name": "get_account_details", "parameters": {"required": ["account_id"]}}},
           {"function": {"name": "get_case_details", "parameters": {"required": ["case_id"]}}},
           {"function": {"name": "approve_case", "parameters": {"required": ["case_id"],
                                                                "properties": {"case_id": {"type": "string"}}}}},
           {"function": {"name": "escalate_case", "parameters": {
               "required": ["case_id", "reason"], "properties": {"case_id": {"type": "string"}, "reason": {
                   "type": "string", "enum": ["over_limit", "daily_cap"]}}}}}]


def test_guard_completes_the_facts_and_carries_the_decision_out():
    st = state(n_min=3)
    for i, amount in enumerate((300, 900, 400, 800)):
        feed(st, i, amount, 650)
    st["members"] = [{"seed": i, "src": prog(650), "ok": True} for i in range(5)]
    ins, t = trans(9, 700, "approve_case")
    tr: dict = {}
    ctx = Ctx(t[:1])
    g = sl.make_guard(st, is_read=is_read, instruction=ins, schemas=SCHEMAS, runner=runner, serving=False, trace=tr)
    plugin = sl.SynthGuard(g, is_read)
    assert plugin.veto(ctx, "get_case_details", {"case_id": "CASE-1009"}) is None
    msg = plugin.veto(ctx, "approve_case", {"case_id": "CASE-1009"})
    assert sl.EXECUTED in msg and tr["source"] == "program-unanimous" and tr["final"] == "executed"
    assert ctx.sources == [("get_account_details", "system:lookup"), ("escalate_case", "system:decision")]
    assert tr["sys_lookups"] == 1 and tr["model_agrees"] is False
    assert plugin.veto(ctx, "finish", {}) is None        # the executor only closes
    tr2: dict = {}
    ctx2 = Ctx(trans(10, 100, "approve_case")[1][:1])
    g2 = sl.make_guard(st, is_read=is_read, instruction=ins, schemas=SCHEMAS, runner=runner, serving=False, trace=tr2)
    assert g2(ctx2, "approve_case", {"case_id": "CASE-1010"}) is None and tr2["final"] == "agreed"
    st["members"][0]["src"] = "def decide(request):\n    raise ValueError('x')\n"   # errors: three must remain
    st["members"][1]["ok"] = st["members"][2]["ok"] = False
    tr3: dict = {}
    g3 = sl.make_guard(st, is_read=is_read, instruction=ins, schemas=SCHEMAS, runner=runner, serving=False, trace=tr3)
    assert g3(Ctx(t[:1]), "approve_case", {"case_id": "CASE-1009"}) is None
    assert tr3["source"] == "model" and tr3["why"] == "program_error"


def test_a_refuted_program_stops_voting_until_repaired():
    st = state(first=100)
    st["members"] = [{"seed": 0, "src": prog(650), "ok": True}, {"seed": 1, "src": prog(450), "ok": True}]
    out = feed(st, 0, 500, 650)       # approve at 500 scored 100: the 450 program is refuted
    assert out["refuted"] == 1 and [m["ok"] for m in st["members"]] == [True, False]
    assert st["members"][0]["good_n"] == 1


class Chat:
    """A proposer that answers every repair with the program for limit 450."""
    def __init__(self):
        self.calls = 0

    def chat(self, msgs, **kw):
        self.calls += 1
        return types.SimpleNamespace(text=f"```python\n{prog(450)}```", usage=types.SimpleNamespace(cost_usd=0.01))


def test_split_scan_finds_the_position():
    f_old = [False] * 40 + [False, True, False, True, True, False]
    f_new = [False, True, False, False, True] + [False] * 41
    sc = sl.split_scan(f_old, f_new)
    assert sc["min"] == 0 and sc["tau"] == 5 and sc["tau_last"] == 41 and sc["old_only"] == 3 and sc["new_only"] == 2
    assert sc["new_fails_before"] == 2


def _changed(new_amounts, k=5):
    st = state(first=1000, seg_min=30)
    amounts = [300, 500, 600, 700, 900, 550, 480, 620] * 5          # 40 cases under limit 650
    for i, a in enumerate(amounts):
        feed(st, i, a, 650)
    st["members"] = [{"seed": i, "src": prog(650), "ok": True, "good_src": prog(650), "good_n": 40, "stuck": 0}
                     for i in range(k)]
    for j, a in enumerate(new_amounts):                              # the limit is now 450
        feed(st, 40 + j, a, 450)
    return st


def test_policy_change_closes_the_segment_instead_of_special_cases():
    st = _changed([500, 300, 600, 700, 550, 480, 620, 900, 520])
    assert not sl.alive(st) and sum(st["recent"]) >= 3     # the old programs fail on the new cases
    assert all(m["val_n"] == 9 and m["val_ok"] == 3 for m in st["members"])   # each new case was a held-out check
    chat = Chat()
    rec = sl.resynth(st, chat, runner)
    # a time-blind repair cannot fit both periods (500 approved before, escalated after): the scan splits
    assert rec["change"]["accepted"] and rec["change"]["votes"] == 5 and rec["change"]["split_adds"] == [0] * 5
    assert st["seg_start"] == 40 and st["segments"][0]["end"] == 40 and st["segments"][0]["programs"][0] == prog(650)
    assert len(sl.alive(st)) == 5 and all("LIMIT = 450" in m["src"] for m in st["members"])
    assert st["cost_usd"] > 0 and st["rounds"][-1]["alive"] == 5
    # 6 failures of the old programs in a 9-case segment: real but thin evidence -> provisional
    assert rec["change"]["provisional"] and st["provisional"] == {"n": 49} and st["changes"][0]["cut"] == 40
    for j, a in enumerate([460, 610, 300]):                # more cases the old programs fail: confirmed
        out = feed(st, 49 + j, a, 450)
    assert st["provisional"] == {"n": 49, "old_fails": 8, "new_fails": 0}   # 8 failures, 12 cases: not yet 16
    for j, a in enumerate([100, 200, 950, 990]):
        out = feed(st, 52 + j, a, 450)
    assert out["provisional"] == "confirmed" and st["provisional"] is None and st["seg_start"] == 40
    assert st["changes"][0]["provisional"] is False


def _case(st, i, amount, decision):
    """A graded full-score case with the given decision, whatever a limit would say."""
    ins, t = trans(i, amount, decision, "over_limit" if decision == "escalate_case" else None)
    return sl.after_episode(st, instruction=ins, transitions=t, score=1.0, is_read=is_read, chat=None, runner=runner)


def test_a_provisional_change_is_judged_on_all_cases_since_the_split():
    st = _changed([500, 300, 600, 700, 900, 100, 480, 950, 200])   # three failures of the old programs
    sl.resynth(st, Chat(), runner)
    assert st["provisional"] and st["seg_start"] == 40
    assert st["segments"][0]["new_programs"] == [prog(450)] * 5    # the accepted programs, frozen
    for j in range(20):                                    # cases both limits explain: no information, NO revert
        out = feed(st, 49 + j, 300 if j % 2 else 900, 450)  # (the former rule reverted after 15 of them)
        assert "provisional" not in out and st["seg_start"] == 40
    assert st["provisional"]["old_fails"] == 3 and st["provisional"]["new_fails"] == 0
    for j, a in enumerate([460, 610, 520]):                # three more failures of the old programs: confirmed
        out = feed(st, 69 + j, a, 450)
    assert out["provisional"] == "confirmed" and st["seg_start"] == 40 and not st.get("reverted")
    # a change that was NOT one: afterwards the accepted programs fail as many cases since the split as the old ones
    st = _changed([500, 300, 600, 700, 900, 100, 480, 950, 200])
    sl.resynth(st, Chat(), runner)
    for j, a in enumerate([520, 300, 560]):                # graded as limit 650 has it: approve
        out = _case(st, 49 + j, a, "approve_case")
        assert "provisional" not in out                    # 1, 1, 2 failures of the accepted programs against 3
    out = _case(st, 52, 610, "approve_case")               # the third: the change explains nothing more -> revert
    assert out["provisional"] == "reverted" and st["seg_start"] == 0 and not st["segments"]
    assert st["changes"][0]["reverted_n"] == 53 and st["changes"][0]["new_fails_then"] == 3
    assert all(m["src"] == prog(650) for m in st["members"])
    assert all(m["anchor_src"] is None for m in st["members"])   # (they were last consistent programs, not anchors)
    assert st["reverted"] is True
    # after a revert only firm evidence is accepted, and that change is final
    st = _changed([500, 300, 600, 700, 900, 100, 480, 950, 200])
    st["reverted"] = True
    rec = sl.resynth(st, Chat(), runner)                   # three failures: not enough after a revert
    assert rec["change"]["accepted"] is False and st["seg_start"] == 0
    for j, a in enumerate([460, 610, 520, 300, 900, 100, 950]):   # six failures in sixteen cases: accepted, final
        feed(st, 49 + j, a, 450)
    rec = sl.resynth(st, Chat(), runner)
    assert rec["change"]["accepted"] and not rec["change"]["provisional"] and st["provisional"] is None
    assert st["seg_start"] == 40


def test_no_split_on_thin_evidence_or_when_a_no_split_program_exists():
    # (1) the false change points of window 0: the old programs fail ONE or TWO late cases -> no vote, no model call
    st = _changed([300, 900, 500, 520])
    chat = Chat()
    st["members"][0].update(src=prog(650) + "# stuck\n")   # (so that a full round has something to repair)
    rec = sl.resynth(st, chat, runner)
    assert rec["change"]["accepted"] is False and rec["change"]["thin"] == 5 and st["seg_start"] == 0
    assert st["suspect"] and not st["segments"]
    calls = chat.calls
    feed(st, 44, 300, 450)
    rec = sl.resynth(st, chat, runner)                      # suspected change, thin evidence: a round without calls
    assert rec["full"] is False and chat.calls == calls and rec["change"]["accepted"] is False
    # (2) enough failing cases, but the new segment is short of seg_new_min
    st = _changed([500, 600, 550, 480, 620, 520])
    rec = sl.resynth(st, Chat(), runner)
    assert rec["change"]["accepted"] is False and rec["change"]["thin"] == 5 and st["seg_start"] == 0
    # (3) full evidence for a split, but EVERY member explains the whole segment without it, adding nothing
    both = ("def decide(request):\n"
            "    c = next(x['result'] for x in request['lookups'] if x['tool'] == 'get_case_details')\n"
            "    lim = 450 if int(c['case_id'][5:]) >= 1040 else 650\n"
            "    if c['amount'] > lim:\n"
            "        return {'tool': 'escalate_case', 'args': {'case_id': c['case_id'], 'reason': 'over_limit'}}\n"
            "    return {'tool': 'approve_case', 'args': {'case_id': c['case_id']}}\n")
    new_amounts = [500, 300, 600, 700, 550, 480, 620, 900, 520]
    st = _changed(new_amounts)
    for m in st["members"]:
        m.update(src=both, ok=True, anchor_src=prog(650))
    rec = sl.resynth(st, Chat(), runner)
    assert len(sl.alive(st)) == 5 and rec["change"]["votes"] == 5 and rec["change"]["accepted"] is False
    assert rec["change"]["why"] == "as many no-split programs as simple" and rec["change"]["no_split_adds"] == [0] * 5
    assert st["seg_start"] == 0
    # ... ONE member doing so against five votes, with the same additions as the split programs, does not stop it
    st = _changed(new_amounts)
    st["members"][0].update(src=both, ok=True, anchor_src=prog(650))
    rec = sl.resynth(st, Chat(), runner)
    assert rec["change"]["accepted"] and rec["change"]["no_split_as_simple"] == 1 and st["seg_start"] == 40
    # ... but one no-split program that adds LESS than the split programs do does

    class Longer(Chat):
        def chat(self, msgs, **kw):
            r = super().chat(msgs, **kw)
            r.text = r.text.replace("    if c['amount'] > LIMIT", "    if c['amount'] < 0:\n        return None\n"
                                    "    if c['amount'] > LIMIT")
            return r
    st = _changed(new_amounts)
    st["members"][0].update(src=both, ok=True, anchor_src=prog(650))
    rec = sl.resynth(st, Longer(), runner)
    assert rec["change"]["votes"] == 5 and rec["change"]["split_adds"] == [1] * 5
    assert rec["change"]["accepted"] is False and rec["change"]["why"] == "a no-split program is simpler"
    # ... while a no-split program that needs MORE conditions than the split programs does not stop the split
    st = _changed(new_amounts)
    st["members"][0].update(src=both.replace("    lim =", "    if c['amount'] < 0:\n        return None\n    lim ="),
                            ok=True, anchor_src=prog(650))
    rec = sl.resynth(st, Chat(), runner)
    assert rec["change"]["accepted"] and rec["change"]["no_split_adds"] == [1] and st["seg_start"] == 40


def test_dispersed_votes_agree_on_a_common_split_position():
    # each voter's EARLIEST zero-failure position differs (a new program that happens to fit some older cases moves
    # it back): positions 90, 92, 105, 107 as in the recorded stream; all are failure-free from 107 on
    n = 131
    pairs = []
    for tau, last in ((107, 110), (105, 112), (90, 108), (92, 111)):
        f_old = [k in (last, 118, 125) for k in range(n)]
        f_new = [k in (3, tau - 1) for k in range(n)]
        sc = sl.split_scan(f_old, f_new)
        assert sc["min"] == 0 and sc["tau"] == tau
        pairs.append((f_old, f_new))
    ps = sl.pooled_split(pairs)
    assert ps["tau"] == 107 and ps["min"] == 0 and ps["zero"] == [True] * 4 and ps["no_split"] == 8
    # truly incompatible records: no common failure-free position for three of them
    f = [False] * 60
    a = ([k in (40, 45, 50) for k in range(60)], [k < 40 and k % 7 == 0 for k in range(60)])
    b = ([k in (10, 12, 14) for k in range(60)], [k < 10 or 30 <= k < 40 for k in range(60)])
    ps = sl.pooled_split([a, a, b, b])
    assert sum(ps["zero"]) == 2 and f == [False] * 60
    # through the change-point rule: the new programs of three members also fit the last old cases (their own
    # earliest position lies 13 cases back: the median the former rule cut at), the others' do not: the common position
    st = _changed([500, 300, 600, 700, 550, 480, 620, 900, 520])
    early = prog(450).replace("    if c['amount'] > LIMIT", "    if 1028 <= int(c['case_id'][5:]) < 1040 and c['amount'] in "
                              "(500, 600, 550, 480, 620):\n        return {'tool': 'approve_case', 'args': "
                              "{'case_id': c['case_id']}}\n    if c['amount'] > LIMIT")

    class Two(Chat):
        def chat(self, msgs, **kw):
            r = super().chat(msgs, **kw)
            if kw.get("meta", {}).get("seed") in (0, 1, 2):
                r.text = f"```python\n{early}```"
            return r
    for m in st["members"]:
        m["anchor_src"] = prog(650)
    rec = sl.resynth(st, Two(), runner)
    assert rec["change"]["accepted"] and sorted(rec["change"]["taus"]) == [27, 27, 27, 40, 40]
    assert rec["change"]["pooled"]["tau"] == 40 and st["seg_start"] == 40


def test_selection_by_held_out_validation_and_the_weighted_test_vote():
    st = state(first=2, k=3, folds=2, min_alive=2)
    for i, a in enumerate((300, 900, 400, 800, 500, 700, 350, 950, 640, 660)):
        feed(st, i, a, 650)
    st["members"] = [{"seed": 0, "src": prog(650), "ok": True, "stuck": 0, "val_n": 8, "val_ok": 8},
                     {"seed": 1, "src": prog(645), "ok": True, "stuck": 0, "val_n": 0, "val_ok": 0},
                     {"seed": 2, "src": prog(655), "ok": True, "stuck": 0, "val_n": 0, "val_ok": 0}]

    class Fold:
        def chat(self, msgs, **kw):   # every candidate: a program that fits its training folds and the held-out one
            return types.SimpleNamespace(text=f"```python\n{prog(648)}```", usage=types.SimpleNamespace(cost_usd=0.01))
    rec = sl.flush(st, Fold(), runner)
    sel = rec["select"]
    assert [c["val_n"] for c in sel["candidates"]] == [5, 5] and all(c["val_ok"] == 5 for c in sel["candidates"])
    # kept: the member with 8 held-out cases right (0.9), then the two fold candidates (6/7), not the unvalidated ones
    assert [(m["score"], m["fold"]) for m in sel["kept"]] == [(0.9, None), (0.8571, 0), (0.8571, 1)]
    assert len(st["members"]) == 3 and len(sl.alive(st)) == 3
    a, b = _canon("approve_case"), _canon("escalate_case", reason="over_limit")
    st["eps"] = [{}] * 60
    d = sl.choose(st, [a, b, b], None, _req(), serving=False)                       # equal weights: plurality
    assert d["decision"] == b and d["why"] == "plurality"
    d = sl.choose(st, [a, b, b], None, _req(), serving=False, weights=[0.97, 0.4, 0.5])
    assert d["decision"] == a and d["why"] == "validation_vote" and d["low_conf"]   # validation outvotes the count
    d = sl.choose(st, [a, a, a], None, _req(), serving=False, weights=[0.1, 0.1, 0.1])   # unanimity is not weighted
    assert d["source"] == "program-unanimous" and not d["low_conf"]


def test_documents_first_and_the_serving_gate():
    st = state(first=1, serve_min=10)
    out = feed(st, 0, 300, 650, chat=Chat())     # after request 1: the documents are compiled (no ensemble before)
    assert out["round"] and len(st["members"]) == 5 and st["last_synth"] == 1
    esc, app = _canon("escalate_case", reason="over_limit"), _canon("approve_case")
    st["sig_ok"] = {sl.signature(esc, _req()): 1}
    st["eps"] = [{}] * 9                         # below serve_min the executor decides, as the plain agent does
    assert sl.choose(st, [esc] * 5, app, _req(), serving=True)["why"] == "gate_n"
    st["eps"] = [{}] * 10                        # from serve_min on a unanimous ensemble decides in serving ...
    assert sl.choose(st, [esc] * 5, app, _req(), serving=True)["source"] == "program-unanimous"
    assert sl.choose(st, [esc] * 5, app, _req(), serving=False)["why"] == "gate_n"   # ... the test gate stays n_min


def test_roster_bound_rejects_per_entity_exceptions():
    from swm2.synth import loop as L
    st = state()
    for i in range(12):
        feed(st, i, 300, 650)
    cases = sl.segment_cases(st)
    src = prog(650) + "SPECIAL = " + repr([f"ACC-{2000 + i}" for i in range(6)]) + "\n"
    obj = sl.docs_obj(st, cases)
    assert len(L.roster_ids(src, obj, cases)) == 6
    r = L.synthesize(None, obj, runner=runner, start=src, roster_max=4, max_iters=0)
    assert not r["consistent"] and r["lint"]
    assert L.synthesize(None, obj, runner=runner, start=prog(650), roster_max=4, max_iters=0)["stop"] == "kept"


def test_outputs_are_held_against_the_tool_schemas():
    st = state()
    sl.note_tools(st, SCHEMAS, is_read)
    assert set(st["tools"]) == {"approve_case", "escalate_case"}          # read tools are not decision tools
    ok = {"tool": "escalate_case", "args": {"case_id": "C", "reason": "over_limit"}}
    assert sl.invalid(ok, st["tools"]) is None and sl.invalid([ok], st["tools"]) is None
    assert "no argument 'reason_code'" in sl.invalid({"tool": "escalate_case", "args": {"case_id": "C", "reason_code": "x"}}, st["tools"])
    assert "must be one of" in sl.invalid({"tool": "escalate_case", "args": {"case_id": "C", "reason": "x"}}, st["tools"])
    assert "needs argument" in sl.invalid({"tool": "escalate_case", "args": {"case_id": "C"}}, st["tools"])
    assert "unknown decision tool" in sl.invalid({"tool": "refuse", "args": {}}, st["tools"])
    run = sl.checked(runner, st["tools"])
    res = run(prog(650, reason="nope"), [_req(700), _req(100)])
    assert "err" in res[0] and "invalid call" in res[0]["err"] and res[1]["out"]["tool"] == "approve_case"


def test_the_system_closes_a_request_it_decided_when_asked_to():
    st = state(n_min=3, close=True)
    for i, amount in enumerate((300, 900, 400, 800)):
        feed(st, i, amount, 650)
    assert sl.closing_call(st) == ("finish", {})          # how full-score cases were closed
    st["members"] = [{"seed": i, "src": prog(650), "ok": True} for i in range(5)]
    ins, t = trans(9, 700, "approve_case")
    ctx, tr = Ctx(t[:1]), {}
    g = sl.make_guard(st, is_read=is_read, instruction=ins, schemas=SCHEMAS, runner=runner, serving=False, trace=tr)
    assert sl.EXECUTED in g(ctx, "approve_case", {"case_id": "CASE-1009"})
    assert [a for a, s_ in ctx.sources if s_ == "system:decision"] == ["escalate_case", "finish"] and tr["closed"]
    # the executor's own decision went through (the programs agree): its closing call is graded too -- a payload
    # that states another decision is held back ONCE; the usual closing call and a repeated one pass
    ctx, tr = Ctx(t[:1]), {}
    g = sl.make_guard(st, is_read=is_read, instruction=ins, schemas=SCHEMAS, runner=runner, serving=False, trace=tr)
    assert g(ctx, "escalate_case", {"case_id": "CASE-1009", "reason": "over_limit"}) is None and tr["final"] == "agreed"
    ctx.execute("escalate_case", {"case_id": "CASE-1009", "reason": "over_limit"})
    msg = g(ctx, "finish", {"decision": "refuse", "reason": "x", "note": "free text"})
    assert sl.HELD in msg and tr["close_held"]
    assert g(ctx, "finish", {"decision": "refuse", "reason": "x"}) is None      # once only
    ctx, tr = Ctx(t[:1]), {}
    g = sl.make_guard(st, is_read=is_read, instruction=ins, schemas=SCHEMAS, runner=runner, serving=False, trace=tr)
    g(ctx, "escalate_case", {"case_id": "CASE-1009", "reason": "over_limit"})
    ctx.execute("escalate_case", {"case_id": "CASE-1009", "reason": "over_limit"})
    assert g(ctx, "finish", {"note": "done"}) is None and "close_held" not in tr   # free text is not a payload
    st["opts"]["close"] = False                                                    # off: nothing is held
    ctx, tr = Ctx(t[:1]), {}
    g = sl.make_guard(st, is_read=is_read, instruction=ins, schemas=SCHEMAS, runner=runner, serving=False, trace=tr)
    g(ctx, "escalate_case", {"case_id": "CASE-1009", "reason": "over_limit"})
    ctx.execute("escalate_case", {"case_id": "CASE-1009", "reason": "over_limit"})
    assert g(ctx, "finish", {"decision": "refuse", "reason": "x"}) is None


def test_flush_repairs_refuted_programs_before_the_snapshot():
    st = state(first=2, k=2)
    st["members"] = [{"seed": 0, "src": prog(450), "ok": True, "stuck": 0}, {"seed": 1, "src": prog(650), "ok": True, "stuck": 0}]
    for i, a in enumerate((300, 400, 440, 900)):
        feed(st, i, a, 450)
    chat = Chat()
    assert sl.flush(st, chat, runner)["cost_usd"] == 0 and chat.calls == 0   # nothing refuted: no model call
    assert all(m["anchor_src"] == m["src"] for m in st["members"])    # the snapshot's programs are the anchors
    feed(st, 4, 500, 450)                                             # the last served request refutes one program
    assert [m["ok"] for m in st["members"]] == [True, False] and st["last_synth"] == 0
    rec = sl.flush(st, Chat(), runner)
    assert rec["alive"] == 2 and all(m["ok"] for m in st["members"]) and sl.flush(st, None, runner) is None


def test_proposer_budget_per_case_throttles_rounds():
    st = state(first=2, k=2, min_alive=2, budget_case=0.01, budget_base=0.0)
    st["members"] = [{"seed": 0, "src": prog(450), "ok": True, "stuck": 0}, {"seed": 1, "src": prog(650), "ok": True, "stuck": 0}]
    chat = Chat()
    for i, a in enumerate((300, 400, 440, 900)):
        feed(st, i, a, 450, chat=chat)
    st["last_synth"], st["cost_usd"] = 4, 1.0              # far beyond 0.01 USD per case
    assert sl.over_budget(st)
    for i, a in enumerate((500, 520, 540)):                # one program is refuted; an early round would be due
        out = feed(st, 4 + i, a, 450, chat=chat)
    assert out["round"] is None and chat.calls == 0 and len(sl.alive(st)) == 1
    st["cost_usd"] = 0.0                                   # within the budget: the early round runs
    out = feed(st, 7, 560, 450, chat=chat)
    assert out["round"] and out["round"]["lean"] is False and chat.calls >= 1 and len(sl.alive(st)) == 2
    st["cost_usd"] = 1.0
    for m in st["members"]:
        m.update(src=prog(650), ok=False, stuck=5)
    st["last_synth"] = -10
    calls = chat.calls
    out = feed(st, 8, 300, 450, chat=chat)                 # over budget, regular round, no ensemble: ONE attempt each
    assert out["round"]["lean"] and chat.calls == calls + 2 and sl.select(st, chat, runner) is None


# ------------------------------------------------------------------------------------------------ resume
class Scripted:
    """A deterministic proposer: reads the listed cases and answers with the program of the limit they show (450 when
    a listed amount between the two limits was escalated and none approved, else 650)."""
    def __init__(self):
        self.calls = 0

    def chat(self, msgs, **kw):
        self.calls += 1
        esc = app = False
        for line in msgs[1]["content"].splitlines():
            if line.startswith('{"id"'):
                c = json.loads(line)
                amount = c["request"]["lookups"][0]["result"]["amount"]
                if 450 < amount <= 650 and c["scored_100"]:
                    esc, app = esc or c["scored_100"][0][0][0] == "escalate_case", app or c["scored_100"][0][0][0] == "approve_case"
        return types.SimpleNamespace(text=f"```python\n{prog(450 if esc and not app else 650)}```",
                                     usage=types.SimpleNamespace(cost_usd=0.01))


W0 = [300, 500, 600, 700, 900, 550, 480, 620] * 5                       # limit 650
W1 = [300, 900, 500, 700, 100, 600, 950, 200, 550, 480, 800, 620, 350, 520, 990, 460, 610, 250] * 2   # limit 450
STREAM = [("w0", W0, 650), ("w1", W1, 450)]


def drive(ckpt, kill=None, legacy=False):
    """The runner's loop (experiments/swm3/slb/run.py cmd_learn): for every window, the cases from the checkpointed
    position on (state saved after each), then the end-of-window flush (saved). ``ckpt``: {"state": JSON text}.
    ``kill`` = (window, position, when): stop there -- "mid": inside the case, after the learning step and before
    the save; "pos": after the save; "flush": after the flush was saved and before the snapshot. -> True when the
    stream completed. Decisions (who decided what, per served request) are logged into the checkpoint."""
    state = json.loads(ckpt["state"])
    st = sl.state_of(state, first=1, every=5, k=5, seg_min=30, serve_min=10)
    chat = Scripted()
    base = 0
    for w, amounts, limit in STREAM:
        for pos in range(int(state["stream"].get(w, 0)), len(amounts)):
            i = base + pos
            d, r = truth(amounts[pos], limit)
            ins, t = trans(i, amounts[pos], d, r, doc=i == 0)
            req = sl.request_of(ins, sl._steps(t[:-2], is_read))  # noqa: SLF001
            ms, _ = sl.voters(st, True)
            outs = [c for c, _ in sl.run_ensemble(ms, req, runner)]
            ch = sl.choose(st, outs, None, req, serving=True)
            sl.after_episode(st, instruction=ins, transitions=t, score=1.0, is_read=is_read, chat=chat, runner=runner)
            if kill == (w, pos, "mid"):
                return False
            state["stream"][w] = pos + 1
            state["log"].append([i, ch["source"], ch["decision"], len(sl.alive(st)), st["seg_start"]])
            ckpt["state"] = json.dumps(state)
            if kill == (w, pos, "pos"):
                return False
        if sl.flush(st, chat, runner, key=None if legacy else w) is not None:
            ckpt["state"] = json.dumps(state)
        if kill == (w, len(amounts), "flush"):
            return False
        base += len(amounts)
    return True


def _run(kills=(), legacy=False):
    ckpt = {"state": json.dumps({"stream": {}, "log": []})}
    for k in kills:
        assert drive(ckpt, kill=k, legacy=legacy) is False
    assert drive(ckpt, legacy=legacy)
    state = json.loads(ckpt["state"])
    st = state["synth"]
    view = {"changes": st.get("changes"), "seg_start": st["seg_start"], "segments": st["segments"],
            "anchors": [m.get("anchor_src") for m in st["members"]], "srcs": [m["src"] for m in st["members"]],
            "provisional": st.get("provisional"), "flushed": st["flushed"], "rounds": len(st["rounds"]),
            "cost": st["cost_usd"], "log": state["log"]}
    return view


def test_kill_and_resume_gives_the_same_change_point_and_decisions():
    ref = _run()
    ch = ref["changes"]
    assert len(ch) == 1 and ch[0]["cut"] == 40 and ref["seg_start"] == 40 and len(ref["log"]) == 76
    n_acc = ch[0]["n"]                                     # the case after which the change was accepted
    assert 48 <= n_acc <= 60
    assert ref["flushed"] == {"w0": 40, "w1": 76}
    assert sum(1 for x in ref["log"] if x[1] != "model") > 40
    w1 = n_acc - 40
    kills = [("w0", 20, "pos"), ("w0", 39, "pos"), ("w0", 40, "flush"), ("w1", 0, "mid"), ("w1", 2, "pos"),
             ("w1", w1 - 3, "pos"), ("w1", w1 - 1, "mid"), ("w1", w1 - 1, "pos"), ("w1", w1, "pos"),
             ("w1", w1 + 4, "mid"), ("w1", 30, "pos"), ("w1", 36, "flush")]
    for k in kills:                                        # one interruption at each position ...
        assert _run([k]) == ref, k
    assert _run(kills) == ref                              # ... and all of them in one stream
    assert _run([("w1", 5, "pos"), ("w1", 6, "mid"), ("w1", 6, "mid"), ("w1", 9, "pos")]) == ref
    # the defect this replaces (a flush identified only by the stream position re-ran for window 0 on every resume
    # and made the CURRENT programs the anchors): resumed after the first new-policy cases were absorbed, the run
    # is not the uninterrupted one
    assert _run(legacy=True)["changes"] == ch
    assert any(_run([("w1", p, "pos")], legacy=True) != _run(legacy=True) for p in (w1 - 1, w1, 30))


def test_flush_is_idempotent_and_keeps_change_point_state():
    ckpt = {"state": json.dumps({"stream": {}, "log": []})}
    drive(ckpt, kill=("w1", 12, "pos"))
    state = json.loads(ckpt["state"])
    st = state["synth"]
    before = copy.deepcopy(st)
    chat = Scripted()
    assert sl.flush(st, chat, runner, key="w0") is None and chat.calls == 0 and st == before
    st["suspect"], st["provisional"] = {"n": 50, "skips": 0}, None
    for m in st["members"]:
        m["cp_src"] = prog(450)
    before = copy.deepcopy(st)
    assert sl.flush(st, chat, runner, key="w0") is None and st == before


# ------------------------------------------------------------------------------------------------ cost
def _suite(n=120):
    st = state(first=10 ** 6)
    for i in range(n):
        feed(st, i, (300, 500, 600, 700, 900, 550, 480, 620, 100, 950)[i % 10], 450)
    cases = sl.segment_cases(st)
    return st, cases, sl.docs_obj(st, cases)


class Record(Scripted):
    def __init__(self):
        super().__init__()
        self.prompts = []

    def chat(self, msgs, **kw):
        self.prompts.append(msgs[1]["content"])
        return super().chat(msgs, **kw)


def test_repair_prompt_lists_failing_cases_and_a_bounded_sample_and_checks_the_whole_suite():
    st, cases, obj = _suite()
    ev = L.evaluate(prog(650), cases, runner)
    n_fail = sum(1 for e in ev if e["verdict"] != "ok")
    assert n_fail == 60                                      # 500, 600, 550, 480, 620 are escalated under 450
    shown, nf = L.sample(cases, ev, 30, seed=3)
    ids = {c["id"] for c in shown}
    assert len(shown) == 30 and nf == 15 and sum(1 for e in ev if e["verdict"] != "ok" and e["id"] in ids) == 15
    kinds = {L.kind(c["ok"][0]) for c in shown if c["id"] not in {e["id"] for e in ev if e["verdict"] != "ok"}}
    assert kinds == {"approve_case()", "escalate_case(reason=over_limit)"}     # passing cases of both strata
    assert L.sample(cases, ev, 30, seed=3)[0] == shown and L.sample(cases, ev, None)[0] is cases
    assert L.sample(cases[:20], None, 30)[0] == cases[:20]    # a suite within the bound is listed whole
    # one failing case: the prompt holds it, the listing is bounded, and the passing sample covers its kinds
    one = prog(450).replace("c['amount'] > LIMIT", "c['amount'] > LIMIT and c['case_id'] != 'CASE-1002'")
    whole, lean = Record(), Record()
    r_w = L.synthesize(whole, obj, runner=runner, start=one, max_iters=3)
    r_l = L.synthesize(lean, obj, runner=runner, start=one, max_iters=3, show_max=24)
    assert r_w["consistent"] and r_l["consistent"] and r_w["program"] == r_l["program"] == prog(450)
    assert r_l["iters"][-1]["verdicts"]["ok"] == 120         # the verdict is on the WHOLE suite
    n_rows = [sum(1 for x in p.splitlines() if x.startswith('{"id"')) for p in (whole.prompts[0], lean.prompts[0])]
    assert n_rows == [120, 24] and "CASE-1002" in lean.prompts[0] and len(lean.prompts[0]) < len(whole.prompts[0]) / 3
    assert "holds 120 graded cases in all; 24 of them are listed" in lean.prompts[0]
    assert "graded cases in all" not in whole.prompts[0]
    # a repair that fits the listed cases but breaks unlisted ones is NOT consistent: the next prompt lists them

    class Breaks(Record):
        def chat(self, msgs, **kw):
            super().chat(msgs, **kw)
            listed = set(re.findall(r'"case_id":"(CASE-\d+)"', msgs[1]["content"]))
            src = prog(450) if len(self.prompts) > 1 else prog(450).replace(
                "    if c['amount'] > LIMIT", f"    if c['case_id'] not in {sorted(listed)!r} and c['amount'] == 900:\n"
                "        return {'tool': 'approve_case', 'args': {'case_id': c['case_id']}}\n    if c['amount'] > LIMIT")
            return types.SimpleNamespace(text=f"```python\n{src}```", usage=types.SimpleNamespace(cost_usd=0.01))
    br = Breaks()
    r = L.synthesize(br, obj, runner=runner, start=one, max_iters=3, show_max=24)
    assert r["consistent"] and [x["fail"] for x in r["iters"]][:2] == [1, r["iters"][1]["fail"]] and r["iters"][1]["fail"] >= 5
    assert len(br.prompts) == 2 and sum(1 for x in br.prompts[1].splitlines() if x.startswith('{"id"')) == 24
    broke = [c for c in cases if "'amount': 900" in str(c["request"]["lookups"]) and c["id"] not in br.prompts[0]]
    assert sum(1 for c in broke if c["request"]["text"] in br.prompts[1]) >= min(len(broke), 5)


class Priced(Scripted):
    def chat(self, msgs, **kw):
        r = super().chat(msgs, **kw)
        r.usage.cost_usd = 0.04
        return r


def test_window_budget_in_usd_is_hard_and_keeps_the_last_consistent_ensemble():
    logs = []
    st = state(first=1, every=5, k=5, seg_min=30, serve_min=10, budget_window=0.25)
    chat = Priced()

    def go(i, amount, limit):
        d, r = truth(amount, limit)
        ins, t = trans(i, amount, d, r, doc=i == 0)
        return sl.after_episode(st, instruction=ins, transitions=t, score=1.0, is_read=is_read, chat=chat,
                                runner=runner, log=logs.append)
    for i, a in enumerate(W0):
        go(i, a, 650)
    # five first programs at 0.04 USD: 0.20 = the serving share (80 %) of the window's 0.25: all five were allowed
    assert chat.calls == 5 and st["cost_usd"] == 0.2 and len(sl.alive(st)) == 5 and st.get("win_hit") is None
    assert sl.window_left(st) == 0.0 and sl.window_left(st, flushing=True) == 0.05
    good = [m["src"] for m in st["members"]]
    for j, a in enumerate(W1[:12]):                           # the policy changes: the programs are refuted ...
        go(40 + j, a, 450)
    # ... and NO proposer call is made: the budget is a bound on USD, not on attempts
    assert chat.calls == 5 and st["cost_usd"] == 0.2 and len(sl.alive(st)) == 0
    assert st["win_hit"] is not None and st["budget_hits"][0]["window_usd"] == 0.2
    assert any("window budget (0.25 USD) was reached" in x and "last consistent ensemble is kept" in x for x in logs)
    assert all(m["stuck"] == 0 for m in st["members"])        # (a refused call is not a failed repair)
    assert sum(1 for r in st["rounds"] if r.get("budget_stop")) == 1
    # the last consistent ensemble of the segment keeps deciding, in serving too (no repair can come), marked stale
    ms, stale = sl.voters(st, serving=True)
    assert [m["src"] for m in ms] == good and stale["refuted"] == 5 and stale["cases_since"] >= 9
    # the end-of-window flush has its reserve (one call), then the next window has a fresh budget
    rec = sl.flush(st, chat, runner, key="w1")
    assert chat.calls == 6 and rec["window_usd"] == 0.24 and st["cost_usd"] <= 0.25
    assert sl.window_spent(st) == 0.0 and st["win_hit"] is None and sl.window_left(st) == 0.2
    for j, a in enumerate(W1[12:17]):
        go(52 + j, a, 450)
    assert chat.calls > 6 and sl.window_spent(st) <= 0.25
    # concurrency: five calls in flight never overshoot (each reserves the dearest call seen)
    st2 = state(first=1, k=5, budget_window=0.125)
    st2["call_max"] = 0.04
    c2 = Priced()
    for i, a in enumerate(W0[:3]):
        d, r = truth(a, 650)
        ins, t = trans(i, a, d, r, doc=i == 0)
        sl.after_episode(st2, instruction=ins, transitions=t, score=1.0, is_read=is_read, chat=c2, runner=runner)
    assert c2.calls == 2 and st2["cost_usd"] == 0.08          # 0.10 for serving: two calls of 0.04, not five


def test_no_ensemble_at_test_uses_the_last_consistent_one_of_the_segment_marked_stale():
    st = state(n_min=4, support_min=0, min_alive=3, k=5)
    for i, a in enumerate((300, 400, 600, 900, 350, 700)):
        feed(st, i, a, 450)
    st["members"] = [{"seed": i, "src": prog(450), "ok": True, "stuck": 0} for i in range(5)]
    feed(st, 6, 800, 450)
    assert st["last_good"]["n"] == 7 and len(st["last_good"]["members"]) == 5
    for m in st["members"][:4]:                               # later cases refute four of the five; no repair
        m["src"] = prog(1000)
    feed(st, 7, 500, 450)
    assert len(sl.alive(st)) == 1 and st["last_good"]["n"] == 7

    def decide(serving):
        ins, t = trans(9, 990, "approve_case")
        ctx, trace = Ctx(t[:1]), {}
        g = sl.make_guard(st, is_read=is_read, instruction=ins, schemas=[], runner=runner, serving=serving, trace=trace)
        return g(ctx, "approve_case", {"case_id": "CASE-1009"}), ctx, trace
    msg, ctx, trace = decide(serving=False)
    assert msg and sl.EXECUTED in msg and trace["source"] == "program-unanimous" and trace["final"] == "executed"
    assert trace["stale"] == {"since_n": 7, "cases_since": 1, "refuted": 0} and trace["n_alive"] == 1
    assert trace["low_conf"] is True
    assert ctx.sources == [("escalate_case", "system:decision")]
    msg, ctx, trace = decide(serving=True)                    # in serving the model decides (a repair is coming)
    assert msg is None and trace["source"] == "model" and trace["why"] == "no_ensemble" and "stale" not in trace
    st["seg_start"] = 5                                       # an ensemble of an EARLIER segment is never used
    msg, ctx, trace = decide(serving=False)
    assert msg is None and trace["why"] == "no_ensemble" and "stale" not in trace
