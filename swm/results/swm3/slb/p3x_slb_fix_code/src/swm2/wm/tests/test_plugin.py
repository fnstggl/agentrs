"""The world model as a runtime plugin: L0 observe on every action, in-task notes on surprise, wm_predict tool."""
from __future__ import annotations

import json
import types

from swm2.runtime.loop import Transition as RTransition
from swm2.wm.plugin import WMPlugin


class Shop:
    """Step-level toy environment (agent-visible strings only)."""

    def __init__(self, status):
        self.status = status
        self.refunded = False

    def execute(self, name, args):
        if name == "get_order":
            st = "refunded" if self.refunded else self.status
            return True, json.dumps({"order_id": args["order_id"], "status": st, "total": 300})
        if name == "refund":
            if self.status != "delivered":
                return False, "Error: order is not delivered"
            self.refunded = True
            return True, f"Refunded {args['amount']} on {args['order_id']}"
        return False, "Error: unknown tool"


def run_task(plugin, k, status):
    env = Shop(status)
    task = types.SimpleNamespace(id=f"task{k}", meta={"t": k})
    ctx = types.SimpleNamespace(task=task)
    plugin.brief(task)
    notes = []
    for step, (a, args) in enumerate([("get_order", {"order_id": f"O-{k}"}),
                                      ("refund", {"order_id": f"O-{k}", "amount": 50}),
                                      ("get_order", {"order_id": f"O-{k}"})]):
        plugin.before_action(ctx, a, args)
        ok, obs = env.execute(a, args)
        notes.append(plugin.after_action(ctx, RTransition(env="shop", task_id=task.id, step=step, action=a,
                                                          args=args, ok=ok, observation=obs, t=k)))
    return ctx, notes


def test_plugin_learns_in_task_and_notes_surprises():
    p = WMPlugin(env="shop")
    for k in range(10):
        run_task(p, k, "delivered")
        p.feedback(f"task{k}", 1.0)
    # effect revealed by the re-read is attributed to the refund
    refund_ids = [t.id for t in p.wm.store.transitions if t.action == "refund"]
    assert p.wm.store.transitions[p.wm.store.by_id[refund_ids[0]]].outcome["effect:order.status"] == "refunded"
    ctx, notes = run_task(p, 99, "pending")
    assert notes[1] and "refund" in notes[1] and "observed" in notes[1]  # in-task note right after the surprise
    # counterfactual query through the executor tool, on the current (pending) state
    tool = p.tools(ctx.task)[0]
    res = tool.handler(ctx, {"action": "refund", "args": {"order_id": "O-99", "amount": 50}})
    out = json.loads(res.observation)
    assert res.ok and out["outcome_dist"] and "rule_ids" in out
    pred = p.predict("task99", "refund", {"order_id": "O-99", "amount": 50})
    assert pred["status"].value == "err:Error: order is not delivered"  # one-shot: learned from one failure


def test_plugin_uses_the_environment_read_classifier():
    """With an adapter-supplied classifier, a dotted read key is not treated as a write: late feedback attaches
    to the real write, and an effect revealed by the re-read is amended onto it."""
    from swm2.wm.model import WorldModel

    class DottedShop(Shop):
        def execute(self, name, args):
            return super().execute(name.split(".", 1)[1], args)

    def run(plugin, k):
        env = DottedShop("delivered")
        task = types.SimpleNamespace(id=f"task{k}", meta={"t": k})
        ctx = types.SimpleNamespace(task=task)
        plugin.brief(task)
        for step, (a, args) in enumerate([("shop.get_order", {"order_id": f"O-{k}"}),
                                          ("shop.refund", {"order_id": f"O-{k}", "amount": 50}),
                                          ("shop.get_order", {"order_id": f"O-{k}"})]):
            plugin.before_action(ctx, a, args)
            ok, obs = env.execute(a, args)
            plugin.after_action(ctx, RTransition(env="shop", task_id=task.id, step=step, action=a, args=args,
                                                 ok=ok, observation=obs, t=k))
        plugin.feedback(task.id, 1.0)

    is_read = lambda key: key.split(".", 1)[1].startswith("get_")  # noqa: E731
    for p in (WMPlugin(WorldModel(is_read=is_read), env="shop"), WMPlugin(env="shop", is_read=is_read)):
        run(p, 1)
        trs = {t.action + str(t.step): t for t in p.wm.store.transitions}
        assert trs["shop.refund1"].outcome.get("reward") == 1.0  # feedback on the write
        assert trs["shop.refund1"].outcome.get("effect:order.status") == "refunded"
        assert "reward" not in trs["shop.get_order2"].outcome
    p = WMPlugin(env="shop")  # default prefix rule: every dotted key is a write, feedback goes to the last call
    run(p, 1)
    trs = {t.action + str(t.step): t for t in p.wm.store.transitions}
    assert trs["shop.get_order2"].outcome.get("reward") == 1.0 and "reward" not in trs["shop.refund1"].outcome
