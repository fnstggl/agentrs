import sys, random, dataclasses
sys.path.insert(0, "cam_live/src")
import torch
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model
from cam_live.contracts import ActionSpec, Cost, OutcomeQuery, OutcomeKind, Level, Modality, new_id
from cam_live.diagnostics.world import LabWorld, LabConfig, AllowAllPolicy, lab_task
from cam_live.reward.selfgoals import GoalFreeMode, GoalFreeBudget
model = build_model(CamLiveConfig.debug())
world = LabWorld(LabConfig(n_channels=4, seed=5)); task = lab_task(world); pol = AllowAllPolicy()
fast = model.new_fast_state()
print("noise mode", fast.noise_mode, "kinds", fast.kinds)
gf = GoalFreeMode(model, fast, GoalFreeBudget(seconds=80*600.0, decisions=80, money=12.0))
tools = {t.name: t for t in world.discover_tools()}
def pairs():
    out = []
    for ch in range(4):
        a = ActionSpec(new_id("act"), "lab.probe", Modality.API, Level.INTERVENTION, arguments={"channel": ch}, est_cost=tools["lab.probe"].est_cost)
        out.append((a, OutcomeQuery(new_id("q"), f"lab.probe.{ch}", OutcomeKind.REAL, 600.0, description="reading returned by the probe")))
    a = ActionSpec(new_id("act"), "lab.noise", Modality.API, Level.INTERVENTION, est_cost=tools["lab.noise"].est_cost)
    out.append((a, OutcomeQuery(new_id("q"), "lab.static", OutcomeKind.REAL, 600.0, description="static gauge reading")))
    return out
b = torch.zeros(1, model.d_model)
seq = []
for step in range(100):
    goals = gf.propose(b, pairs())
    if not goals: print("stopped at", step, gf.budget.remaining()); break
    g = goals[0]
    res = world.execute(g.action, pol.authorize(g.action, task, {}))
    y = res.observations[0].quantities[0].value
    gf.resolve(g, y, res.cost)
    seq.append((g.key.split("|")[0][4:] + g.key[-1], g.status[:3], round(g.realised_progress, 3), round(g.predicted_progress, 3), round(g.score*1e3, 4)))
print(seq)
print(gf.report())
