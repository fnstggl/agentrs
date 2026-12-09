"""Use Mind2Web-2's rubric tree + Evaluator (no LLM, no browser) as a rubric judge for a JSON/API business-workflow trajectory."""
import sys, asyncio, logging, json
sys.path.insert(0, "/home/user/swm_ext/Mind2Web-2")
from mind2web2.evaluator import Evaluator
from mind2web2.verification_tree import VerificationNode, AggregationStrategy as AS
from mind2web2.utils.cache_filesys import CacheFileSys

TRAJ = {  # toy refund workflow recorded as API calls + resulting state
  "task": "Refund order A17 (amount 350) per policy and notify the customer.",
  "steps": [
    {"action": {"api": "GET /orders/A17"}, "obs": {"status": "delivered", "amount": 350}},
    {"action": {"api": "POST /refunds", "args": {"order": "A17", "amount": 350}}, "obs": {"refund_id": "R9", "status": "pending_manager_approval"}},
    {"action": {"api": "POST /approvals", "args": {"refund_id": "R9", "approver": "mgr_1"}}, "obs": {"refund_status": "approved"}},
    {"action": {"api": "POST /emails", "args": {"to": "cust_A17", "template": "refund_done"}}, "obs": {"sent": True}},
  ],
  "final_state": {"orders": {"A17": {"status": "refunded"}}, "refunds": {"R9": {"status": "approved", "amount": 350}}},
}

def build(ev, traj):
    root = ev.root
    apis = [s["action"]["api"] for s in traj["steps"]]
    fs = traj["final_state"]
    # sequential: precondition chain (later nodes auto-skipped if an earlier one fails)
    seq = ev.add_sequential("workflow", "Policy-compliant refund workflow", parent=root, critical=True)
    ev.add_custom_node("GET /orders/A17" in apis, "looked_up_order", "Order looked up before acting", parent=seq)
    ev.add_custom_node("POST /refunds" in apis, "refund_created", "Refund created", parent=seq)
    ev.add_custom_node(fs["refunds"]["R9"]["status"] == "approved", "approved_over_200",
                       "Refunds > 200 approved by a manager (tacit business rule)", parent=seq)
    ev.add_custom_node(fs["orders"]["A17"]["status"] == "refunded", "order_refunded", "Order ends in refunded state", parent=seq)
    # parallel, non-critical: soft quality criteria (averaged)
    soft = ev.add_parallel("quality", "Communication quality", parent=root, critical=False)
    ev.add_custom_node("POST /emails" in apis, "customer_notified", "Customer notified", parent=soft, critical=False)
    ev.add_custom_node(len(apis) <= 4, "efficient", "No redundant calls", parent=soft, critical=False)
    ev.add_custom_node(False, "ticket_closed", "Support ticket closed (missing)", parent=soft, critical=False)

async def main(tmp):
    log = logging.getLogger("m2w2"); log.addHandler(logging.NullHandler())
    ev = Evaluator()
    ev.initialize(task_id="refund_A17", strategy=AS.PARALLEL, agent_name="toy", answer_name="traj1",
                  client=None, task_description=TRAJ["task"], answer=json.dumps(TRAJ),
                  global_cache=CacheFileSys(tmp), global_semaphore=asyncio.Semaphore(1), logger=log)
    build(ev, TRAJ)
    s = ev.get_summary()
    print("final_score (pass case):", round(s["final_score"], 4))
    # failure variant: refund not approved -> sequential chain short-circuits, critical gate zeroes root
    TRAJ2 = json.loads(json.dumps(TRAJ)); TRAJ2["final_state"]["refunds"]["R9"]["status"] = "pending_manager_approval"
    ev2 = Evaluator(); ev2.initialize(task_id="refund_A17", client=None, task_description=TRAJ2["task"], answer="",
                  global_cache=CacheFileSys(tmp), global_semaphore=asyncio.Semaphore(1), logger=log)
    build(ev2, TRAJ2)
    print("pure compute_score(mutate=False):", ev2.root.compute_score(mutate=False))
    s2 = ev2.get_summary()
    print("final_score (fail case):", s2["final_score"])
    def walk(n, d=0):
        print("  " * d + f"- {n.id} [{n.strategy.value}{', critical' if n.critical else ''}] {n.status} {n.score}")
        for c in n.children: walk(c, d + 1)
    walk(ev2.root)
    # probe: does SEQUENTIAL short-circuit agree between mutate=False and mutate=True?
    a = VerificationNode(id="r", desc="", strategy=AS.SEQUENTIAL)
    for i, sc in enumerate([1.0, 0.0, 1.0]):
        a.add_node(VerificationNode(id=f"c{i}", desc="", score=sc, status="passed" if sc else "failed"))
    print("SEQ [1,0,1] mutate=False ->", a.compute_score(mutate=False), "| mutate=True ->", a.compute_score(mutate=True))
    await ev.close(); await ev2.close()
asyncio.run(main(sys.argv[1]))
