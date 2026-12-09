"""Pipeline smoke test on a toy order-desk environment (NOT a reported result).

Hidden policy: refunds over $100 require calling request_manager_approval first; the grader fails the task
otherwise. Checks that the full loop runs: act -> feedback -> map/rule/skill edits -> later reuse.
"""
import json, sys, random
from pathlib import Path
from swm.agent import Task, run_episode
from swm.learner import Learner, Outcome, LearnerConfig
from swm.llm import LLMClient
from swm.store import SWM

TOOLS = {
    "get_order": ("Look up an order by id.", {"order_id": "string"}),
    "request_manager_approval": ("Ask a manager to approve an action on an order.", {"order_id": "string", "action": "string"}),
    "refund_order": ("Refund an order in full.", {"order_id": "string"}),
}


class OrderDesk:
    def __init__(self, seed):
        r = random.Random(seed)
        self.orders = {f"O{seed}{i}": {"amount": r.choice([40, 80, 150, 300]), "status": "delivered"} for i in range(3)}
        self.approved = set(); self.log = []

    def tool_schemas(self):
        return [{"type": "function", "function": {"name": n, "description": d, "parameters": {
            "type": "object", "properties": {k: {"type": t} for k, t in p.items()}, "required": list(p)}}}
            for n, (d, p) in TOOLS.items()]

    def execute(self, name, args):
        self.log.append((name, args))
        oid = args.get("order_id")
        if name not in TOOLS:
            return False, f"unknown tool {name}"
        if oid not in self.orders:
            return False, f"order {oid} not found"
        o = self.orders[oid]
        if name == "get_order":
            return True, json.dumps({"order_id": oid, **o})
        if name == "request_manager_approval":
            self.approved.add(oid); return True, json.dumps({"approved": True})
        if name == "refund_order":
            if o["status"] == "refunded":
                return False, "already refunded"
            o["status"] = "refunded"; return True, json.dumps({"status": "refunded", "amount": o["amount"]})

    def grade(self, oid):
        o = self.orders[oid]
        if o["status"] != "refunded":
            return False, "order was not refunded"
        if o["amount"] > 100 and oid not in self.approved:
            return False, "Reviewer: refunds above $100 must be approved by a manager before refunding."
        return True, "ok"


def main():
    run_id = "smoke-toy"
    llm = LLMClient(sys.argv[1] if len(sys.argv) > 1 else "ds-flash", run_id=run_id, run_cap_usd=0.30, thinking=False)
    swm = SWM()
    learner = Learner(llm, swm, LearnerConfig(consolidate_every=4), {n: d for n, (d, _) in TOOLS.items()})
    out = Path(__file__).resolve().parents[1] / "results" / run_id
    rows = []
    for t in range(6):
        env = OrderDesk(seed=t)
        oid = max(env.orders, key=lambda k: env.orders[k]["amount"]) if t % 2 == 0 else min(env.orders, key=lambda k: env.orders[k]["amount"])
        task = Task(id=f"toy{t}", instruction=f"Customer asks for a full refund of order {oid}. Handle it.")
        ep = run_episode(llm, env, task, swm=swm, max_steps=10)
        ok, fb = env.grade(oid)
        rec = learner.learn(ep, Outcome(ok, feedback=fb))
        rows.append({"task": t, "amount": env.orders[oid]["amount"], "pass": ok, "actions": ep.n_reasoned_actions,
                     "skills": ep.n_skill_calls, "act_cost": round(ep.usage.cost_usd, 5),
                     "learn_cost": round(rec["cost_usd"], 5), "edits": [(e["kind"], e["op"], e["id"]) for e in rec["edits"]]})
        print(json.dumps(rows[-1]))
    swm.save(out)
    print(json.dumps(swm.size_stats()))
    for r in swm.active_rules():
        print("RULE", r.id, r.status, r.confidence, r.text())
    for s in swm.active_skills():
        print("SKILL", s.name, s.status, s.n_ok, s.n_runs, "\n" + s.code)


if __name__ == "__main__":
    main()
