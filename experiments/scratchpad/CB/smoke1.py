import sys, tempfile, json
sys.path.insert(0, "/workspace/camlive/cam_live/tests/integration")
from cam_live.agent import CamLiveAgent
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from int_helpers import DriverState, agent_config, drive, lab_config
clock = SimClock()
agent = CamLiveAgent(agent_config(seed=0, selection_rule="backbone_prior", id_salt="x"), tempfile.mkdtemp(), clock=clock)
world = LabWorld(lab_config(300, target=30), clock)
ver = LabVerifier(world)
agent.attach_verifier(ver)
task = lab_task(world, "assigned_0")
agent.set_objective(task)
out = drive(agent, world, clock, ver, DriverState(), 10)
for d in out:
    print(d["operation"], [round(x,3) for x in d["probabilities"]][:6])
recs = agent.store.trajectory(task.objective_id)
r = recs[-1]
sel = r.decision.diagnostics.get("selection", {})
print(json.dumps({k: sel.get("prior_residual", {}).get(k) for k in ("weight","share_tv","prior_spread","z_bb_chosen","z_cam_chosen","n_without_prior","novelty_logp")}, default=str)[:900])
print(r.decision.exploration, agent.counters.get("prior_errors"), agent.last.get("prior_error"))
print("pool", agent.novelty_pool, "pending", len(agent.prior_pending), "cal n", len(agent.decider.prior_calibration))
agent.close()
