"""A tiny deterministic tool environment with hidden rules, for tests. The world model never sees the rules.

Tools: ``get_order(order_id)`` and ``refund(order_id, amount)``. Hidden mechanics of ``refund``:

* status ``err:not delivered`` if the order is not delivered; else ``err:exceeds total`` if amount > order total;
  else ``ok`` and the order becomes ``refunded`` (``effect:order.status``);
* reward (episode feedback, a business policy): 0 if the refund was not ok or amount > ``threshold``, else 1.
  With ``drift_at`` set, the threshold drops to ``threshold_after`` from that time on.
"""
from __future__ import annotations

import random
from typing import Any

from swm2.wm.records import Query, Transition


class ToyShop:
    def __init__(self, threshold: float = 200, drift_at: float | None = None, threshold_after: float = 100):
        self.threshold = threshold
        self.drift_at = drift_at
        self.threshold_after = threshold_after

    def thr(self, t: float) -> float:
        return self.threshold_after if self.drift_at is not None and t >= self.drift_at else self.threshold

    def refund_outcome(self, pre: dict[str, Any], args: dict[str, Any], t: float) -> dict[str, Any]:
        if pre.get("order.status") != "delivered":
            return {"status": "err:not delivered", "reward": 0.0}
        if args["amount"] > pre["order.total"]:
            return {"status": "err:exceeds total", "reward": 0.0}
        return {"status": "ok", "effect:order.status": "refunded",
                "reward": 0.0 if args["amount"] > self.thr(t) else 1.0}

    def episode(self, rng: random.Random, t: float, ep: str, amount: float | None = None,
                status: str | None = None, total: float | None = None) -> list[Transition]:
        oid = f"O-{rng.randrange(10**5):05d}"
        st = status or rng.choice(["delivered", "delivered", "delivered", "pending"])
        tot = total if total is not None else float(rng.choice([50, 120, 300, 450, 800, 1000]))
        amt = amount if amount is not None else float(rng.choice([20, 60, 110, 150, 180, 250, 320, 400, 700]))
        get = Transition(id=f"{ep}:s0", episode=ep, step=0, action="get_order", args={"order_id": oid}, pre={},
                         outcome={"status": "ok", "shape": "obj{order_id,status,total}"}, t=t)
        pre = {"order.order_id": oid, "order.status": st, "order.total": tot, "#order": 1}
        ref = Transition(id=f"{ep}:s1", episode=ep, step=1, action="refund", args={"order_id": oid, "amount": amt},
                         pre=pre, outcome=self.refund_outcome(pre, {"amount": amt}, t), t=t)
        return [get, ref]

    def stream(self, n_episodes: int, seed: int = 0, t0: float = 0.0) -> list[Transition]:
        rng = random.Random(seed)
        out: list[Transition] = []
        for k in range(n_episodes):
            out += self.episode(rng, t0 + k, f"e{seed}-{k}")
        return out

    def query(self, amount: float, status: str = "delivered", total: float = 1000.0, t: float = 0.0) -> Query:
        pre = {"order.order_id": "O-00001", "order.status": status, "order.total": total, "#order": 1}
        return Query(pre=pre, action="refund", args={"order_id": "O-00001", "amount": amount}, t=t)

    def transition_for(self, q: Query, tid: str) -> Transition:
        return Transition(id=tid, episode=tid, step=0, action=q.action, args=q.args, pre=q.pre,
                          outcome=self.refund_outcome(q.pre, q.args, q.t or 0.0), t=q.t)
