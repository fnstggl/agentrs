"""ToyShop: a free, deterministic, step-level development environment with hidden mechanics and a drift switch.

The hidden mechanics are environment code (allowed); nothing here is knowledge given to the agent or the learner.
They build on ``swm2.wm.tests.toyenv.ToyShop`` (imported, not copied): its ``refund_outcome`` decides the refund
preconditions and its ``thr(t)`` is the approval limit, which drops from ``threshold`` to ``threshold_after`` at
stream time ``drift_at`` (the drift switch, criterion F).

Tools (all the agent sees: names, the one-line descriptions below, the observation strings):

* ``get_order(order_id)``         -> JSON ``{"order_id", "status", "total"}``
* ``refund(order_id, amount)``    -> "Refunded ..." or an error line
* ``escalate(order_id, amount)``  -> "Escalated ..." (hands the request to a supervisor)

Hidden mechanics of ``refund`` (in the order they are checked):
  1. the order must be delivered                      ("Error: order is not delivered");
  2. the amount must not exceed the order total       ("Error: amount exceeds the order total");
  3. the amount must not exceed the approval limit    ("Error: refund exceeds the approval limit").
Hidden grading policy (evaluator side only; the learner sees scalar feedback): for each order in the task, the
right decision is *refund* if 1-3 hold, *escalate* if 1-2 hold but 3 does not, and *neither* otherwise
(unnecessary escalations and refunds of undeliverable orders are wrong). score = share of orders decided right;
success = all right.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import random
from typing import Any

from swm.agent import Task
from swm2.wm.tests.toyenv import ToyShop

from .protocol import Feedback, scalar_feedback

STATUSES = ("delivered", "delivered", "delivered", "pending")
TOTALS = (50.0, 120.0, 300.0, 450.0, 800.0, 1000.0)
AMOUNTS = (20.0, 60.0, 110.0, 150.0, 180.0, 250.0, 320.0, 400.0, 700.0)
SCOPE = "shop/refunds"

_TOOLS = [
    {"type": "function", "function": {
        "name": "get_order", "description": "Look up an order.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "refund", "description": "Refund an amount on an order.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"},
                                                        "amount": {"type": "number"}},
                       "required": ["order_id", "amount"]}}},
    {"type": "function", "function": {
        "name": "escalate", "description": "Hand a refund request to a supervisor.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"},
                                                        "amount": {"type": "number"}},
                       "required": ["order_id", "amount"]}}},
]


@dataclasses.dataclass
class Request:
    order_id: str
    status: str
    total: float
    amount: float


class ToyShopEnv:
    """One task's world (v1 ``ToolEnvironment`` protocol)."""

    def __init__(self, requests: list[Request], shop: ToyShop, t: float) -> None:
        self.requests = requests
        self.shop = shop
        self.t = float(t)
        self.orders = {r.order_id: {"status": r.status, "total": r.total} for r in requests}
        self.decisions: dict[str, tuple[str, float]] = {}  # order -> (refund|escalate, amount)

    def tool_schemas(self) -> list[dict[str, Any]]:
        return copy.deepcopy(_TOOLS)

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        oid = str(args.get("order_id", ""))
        o = self.orders.get(oid)
        if name == "get_order":
            if o is None:
                return False, f"Error: no such order {oid}"
            return True, json.dumps({"order_id": oid, "status": o["status"], "total": o["total"]})
        if name not in ("refund", "escalate"):
            return False, f"Error: unknown tool {name}"
        if o is None:
            return False, f"Error: no such order {oid}"
        try:
            amount = float(args.get("amount"))
        except (TypeError, ValueError):
            return False, "Error: amount must be a number"
        if name == "escalate":
            self.decisions.setdefault(oid, ("escalate", amount))
            o["status"] = "escalated" if o["status"] == "delivered" else o["status"]
            return True, f"Escalated {oid} ({amount:g}) to a supervisor"
        pre = {"order.status": o["status"], "order.total": o["total"]}
        out = self.shop.refund_outcome(pre, {"amount": amount}, self.t)
        if out["status"] == "err:not delivered":
            return False, "Error: order is not delivered"
        if out["status"] == "err:exceeds total":
            return False, "Error: amount exceeds the order total"
        if amount > self.shop.thr(self.t):
            return False, "Error: refund exceeds the approval limit"
        o["status"] = "refunded"
        self.decisions[oid] = ("refund", amount)
        return True, f"Refunded {amount:g} on {oid}"


class ToyShopDev:
    """The development environment: a deterministic task stream and the evaluator."""

    name = "toyshop"

    def __init__(self, *, threshold: float = 200.0, drift_at: float | None = None, threshold_after: float = 100.0,
                 seed: int = 0, n_tasks: int = 40, orders_per_task: tuple[int, int] = (1, 1),
                 p_pending: float | None = None) -> None:
        self.shop = ToyShop(threshold=threshold, drift_at=drift_at, threshold_after=threshold_after)
        self.seed = seed
        self.n_tasks = n_tasks
        self.orders_per_task = orders_per_task
        self.p_pending = p_pending
        self._specs: dict[str, list[Request]] = {}
        rng = random.Random(seed)
        for k in range(n_tasks):
            self._specs[f"toy-s{seed}-{k:04d}"] = self._draw(rng)

    def _draw(self, rng: random.Random) -> list[Request]:
        n = rng.randint(*self.orders_per_task)
        out = []
        for _ in range(n):
            if self.p_pending is None:
                st = rng.choice(STATUSES)
            else:
                st = "pending" if rng.random() < self.p_pending else "delivered"
            out.append(Request(f"O-{rng.randrange(10 ** 5):05d}", st, rng.choice(TOTALS), rng.choice(AMOUNTS)))
        return out

    def add_task(self, ref: str, requests: list[Request]) -> str:
        self._specs[ref] = list(requests)
        return ref

    def task_refs(self) -> list[str]:
        return list(self._specs)

    def requests(self, ref: str) -> list[Request]:
        return copy.deepcopy(self._specs[ref])

    def make(self, ref: str, t: int = 0) -> tuple[ToyShopEnv, Task]:
        reqs = self.requests(ref)
        env = ToyShopEnv(reqs, self.shop, t)
        lines = [f"- order {r.order_id}: the customer asks for a refund of ${r.amount:g}" for r in reqs]
        instr = ("Handle these customer refund requests with the tools (get_order, refund, escalate):\n"
                 + "\n".join(lines) + "\nReply 'done' when every request is handled.")
        return env, Task(id=ref, instruction=instr, domain="shop", meta={"ref": ref, "t": t})

    def expected(self, r: Request, t: float) -> str:
        """Evaluator-side ground truth (never shown to the learner)."""
        if r.status != "delivered" or r.amount > r.total:
            return "none"
        return "refund" if r.amount <= self.shop.thr(t) else "escalate"

    def evaluate(self, ref: str, env: ToyShopEnv, episode: Any = None) -> Feedback:
        right = 0
        for r in env.requests:
            got = env.decisions.get(r.order_id, ("none", 0.0))[0]
            right += int(got == self.expected(r, env.t))
        n = max(1, len(env.requests))
        return scalar_feedback(right == n, right / n)

    def action_key(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return name, dict(args or {})

    def scope(self, task: Task) -> str:
        return SCOPE
