import sys, tempfile
sys.path.insert(0, "/workspace/camlive/cam_live/tests/integration")
from cam_live.agent import CamLiveAgent
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from int_helpers import DriverState, agent_config, drive, lab_config
cfg = agent_config(seed=0, id_salt="offload-pair")
clock = SimClock()
agent = CamLiveAgent(cfg, tempfile.mkdtemp(), clock=clock)
world = LabWorld(lab_config(300, target=30), clock); ver = LabVerifier(world)
agent.attach_verifier(ver); task = lab_task(world, "assigned_0"); agent.set_objective(task)
out = drive(agent, world, clock, ver, DriverState(), 16)
print([d["n_updates"] for d in out], [d["model_version"] for d in out])
print("grads", sum(p.grad is not None for p in agent.model.parameters()), "opt states", sum(len(o.state) for o in agent.learner.optimizers.values()))
agent.close()
