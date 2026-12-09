import json
import pytest
from swm.skills import SkillRuntime, validate_skill_source, SkillValidationError
from swm.store import SWM, Rule, Skill, MapEntry


def make_env():
    state = {"o1": {"status": "pending"}}
    log = []

    def act(name, args):
        log.append((name, args))
        if name == "get_order":
            o = state.get(args["order_id"])
            return (o is not None, json.dumps(o) if o else "order not found")
        if name == "cancel":
            o = state[args["order_id"]]
            if o["status"] != "pending":
                return False, "cannot cancel"
            o["status"] = "cancelled"
            return True, json.dumps({"ok": True})
        return False, f"unknown action {name}"
    return act, state, log


GOOD = '''
def cancel_order(order_id):
    """Cancel a pending order. PRE: pending. POST: cancelled."""
    o = call("get_order", order_id=order_id)
    require(o.get("status") == "pending", "not pending")
    call("cancel", order_id=order_id)
    check(call("get_order", order_id=order_id)["status"] == "cancelled", "not cancelled")
    return "done"
'''

COMPOSED = '''
def cancel_twice(order_id):
    cancel_order(order_id)
    return cancel_order(order_id)
'''


def test_skill_runs_and_postcondition():
    act, state, log = make_env()
    rt = SkillRuntime(act, {"cancel_order": GOOD})
    r = rt.run("cancel_order", {"order_id": "o1"})
    assert r.ok and r.result == "done" and state["o1"]["status"] == "cancelled"
    assert len(r.actions) == 3


def test_precondition_and_composition():
    act, state, log = make_env()
    rt = SkillRuntime(act, {"cancel_order": GOOD, "cancel_twice": COMPOSED})
    r = rt.run("cancel_twice", {"order_id": "o1"})
    assert not r.ok and r.error_type == "PreconditionFailed"
    assert r.nested_skills == ["cancel_order", "cancel_order"]


@pytest.mark.parametrize("src", [
    "import os\ndef f():\n    return 1",
    "def f():\n    return ().__class__",
    "def f():\n    return eval('1')",
    "def f():\n    return open('/etc/passwd')",
    "def f():\n    global x\n    return 1",
])
def test_validation_rejects(src):
    with pytest.raises(SkillValidationError):
        validate_skill_source(src)


def test_infinite_loop_bounded():
    act, _, _ = make_env()
    rt = SkillRuntime(act, {"spin": "def spin():\n    while True:\n        pass\n"}, max_lines=5000)
    r = rt.run("spin", {})
    assert not r.ok and "line budget" in r.error


def test_unknown_builtin_blocked():
    act, _, _ = make_env()
    rt = SkillRuntime(act, {"f": "def f():\n    return __builtins__\n"})
    r = rt.run("f", {})
    assert not r.ok


def test_store_roundtrip_and_changelog(tmp_path):
    s = SWM()
    rid = s.new_rule_id()
    s.apply("add", "rule", rid, Rule(id=rid, kind="policy", statement="Refunds over $500 need manager approval",
                                     tags=["refund"]), episode="ep1", reason="feedback")
    s.apply("add", "map", "get_order", MapEntry(action="get_order", summary="read order"), episode="ep1", reason="obs")
    s.apply("add", "skill", "cancel_order", Skill(name="cancel_order", signature="cancel_order(order_id)", doc="",
                                                  code=GOOD), episode="ep1", reason="synth")
    s.apply("retire", "rule", rid, None, episode="ep2", reason="contradicted")
    s.episodes_seen.append("ep1")
    s.save(tmp_path)
    t = SWM.load(tmp_path)
    assert t.rules[rid].status == "retired" and "get_order" in t.map and "cancel_order" in t.skills
    lines = (tmp_path / "changelog.jsonl").read_text().strip().splitlines()
    assert len(lines) == 4 and json.loads(lines[-1])["op"] == "retire"
    assert t.size_stats()["rules_active"] == 0


def test_retrieval_prefers_relevant():
    s = SWM()
    for i, txt in enumerate(["refund needs manager approval", "shipping address change only before shipment",
                             "greet the customer by name"] + [f"filler rule {j}" for j in range(20)]):
        rid = s.new_rule_id()
        s.apply("add", "rule", rid, Rule(id=rid, kind="policy", statement=txt), episode="e", reason="t")
    top = s.retrieve_rules("customer wants a refund for order", k=3)
    assert "refund" in top[0].statement


def test_tool_arg_named_action():
    def act(name, args):
        return True, json.dumps({"got": args})
    rt = SkillRuntime(act, {"f": "def f():\n    return call('approve', order_id='o', action='refund')\n"})
    r = rt.run("f", {})
    assert r.ok and r.result["got"]["action"] == "refund"


def test_replay_gate_rejects_unseen_writes_and_admits_faithful_skill():
    from swm.learner import Learner, LearnerConfig
    from swm.skills import SkillRuntime
    from swm.store import SWM, Skill

    class Env:
        def __init__(self):
            self.db = {"a": 1}

        def execute(self, name, args):
            if name == "get":
                return True, json.dumps({"v": self.db.get(args["k"])})  # real envs return text
            if name == "put":
                self.db[args["k"]] = args["v"]
                return True, '{"ok": true}'
            if name == "delete":
                self.db.pop(args["k"], None)
                return True, '{"ok": true}'
            return False, "unknown"

    lr = Learner(llm=None, swm=SWM(), config=LearnerConfig(replay_gate=True))
    lr.is_write = lambda key: key in ("put", "delete")
    def replay(src, name, args):
        env = Env()  # one fresh copy of the start state per replay
        return SkillRuntime(lambda n, a: env.execute(n, a), src).run(name, args)

    lr.replay_fn = replay
    ep = None  # the gate only needs the episode's action keys, passed separately
    good = Skill(name="set_val", signature="set_val(k, v)", doc="", params={"k": "", "v": ""},
                 code="def set_val(k, v):\n    call('put', k=k, v=v)\n    r = call('get', k=k)\n    check(r['v'] == v, 'not set')\n")
    bad = Skill(name="wipe", signature="wipe(k)", doc="", params={"k": ""},
                code="def wipe(k):\n    call('delete', k=k)\n")
    keys = {"get", "put"}
    assert lr._replay_gate(ep, good, {"k": "a", "v": 2}, keys)["admitted"]
    v = lr._replay_gate(ep, bad, {"k": "a"}, keys)
    assert not v["admitted"] and "never made" in v["reason"]
    assert not lr._replay_gate(ep, good, None, keys)["admitted"]
