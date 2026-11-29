import json, os, sys, tempfile, collections
os.environ.setdefault("PYTHONHASHSEED", "0")
from cam_live.eval.competence import arm_config, build_arm, run_one
from cam_live.eval import workshop as W
from cam_live.validation import OffsetClock
tmp = tempfile.mkdtemp(dir=sys.argv[1])
clock = OffsetClock()
cfg = arm_config("Bp", 0, real=False, sets=["agent.selection_rule=calibrated_residual", "agent.proposer_max_new_tokens=24"])
agent = build_arm("Bp", cfg, os.path.join(tmp, "agent"), clock)
comp = W.WorkshopComputer(0, clock, audit_every=2)
orig = agent.reconcile
log = collections.Counter()
def rec(outcomes, verified=None):
    for o in outcomes:
        q = agent.store.query(o.query_id)
        log[(q.metric.split(".from.")[0] if q else "?", str(o.status))] += 1
    info = orig(outcomes, verified)
    if info.get("resolve_error"): log["ERR " + info["resolve_error"][:150]] += 1
    return info
agent.reconcile = rec
r = run_one(agent, comp, "HMX", "0", 0, "o", os.path.join(tmp, "obj0"), clock, max_decisions=8, k=6, budget_s=900, learn_budget_s=3.0)
print("reconciled outcomes", dict(log))
regs = agent.predictions.records()
c = collections.Counter((p.query.metric.split(".from.")[0], str(p.resolved_status)) for p in regs if "units" in p.query.metric)
print(c)
print("alias", len(agent.predictor._alias))
print(json.dumps(agent.decider.la.summary()["skill"], default=str)[:800])
for x in agent.store.trajectory("o"):
    d = x.decision; a = d.chosen
    print(a.operation, a.arguments, [ (o.query_id[:8], o.status, o.value) for o in x.outcomes][:3], [q.metric[:40] for q in x.pending_queries][:3])
