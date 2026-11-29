import sys, time, os, tempfile, json, random, dataclasses
sys.path.insert(0, "/workspace/camlive/cam_live/src")
import torch
torch.set_num_threads(4)
from cam_live.credit.labkit import *
from cam_live.credit.learner import LearnerSettings
from cam_live.config import CamLiveConfig
from cam_live.diagnostics.world import LabConfig, LabWorld
from cam_live.learning_api import UpdatePlan
from cam_live.credit.select import EstimatorSelector
d = tempfile.mkdtemp()
cfg = CamLiveConfig.debug()
cfg.optim.lr_heads = 2e-3
BETA = 1e-6
E, NPER, T, STEPS = int(sys.argv[1]), int(sys.argv[2]), 5, int(sys.argv[3])
lab = build_lab(os.path.join(d, "s.sqlite"), cfg, world=False, policy=False, credit=True, beta=BETA,
                settings=LearnerSettings.from_cfg(cfg, batch_size=32, val_fraction=0.15), selector=EstimatorSelector(min_experiments=5))
lab.rudder.max_trajectories = 32; lab.cocoa.max_trajectories = 32
base = LabConfig(n_channels=3, noisy_tv=False, mean_delay_s=(3600.0, 86400.0), family="lab/credit")
def later(world, rng):
    c = world.cfg
    return [mk_action("lab.act", channel=c.n_channels - 1, effort=2), mk_action("lab.act", channel=0, effort=rng.randint(1, 3)),
            mk_action("lab.act", channel=1, effort=rng.randint(1, 3)), mk_action("wait", Modality.INTERNAL, seconds=3600.0), mk_action("lab.unlock")]
W = {"lab.act": 0.15, "wait": 0.1, "lab.unlock": 0.1}
def weight(a, world):
    return 0.5 if (a.operation == "lab.act" and a.arguments["channel"] == world.cfg.n_channels - 1) else W[a.operation]
t = time.time()
truth = {}
for e in range(E):
    xid = f"x{e}"
    register_experiment(lab.store, xid, ["unlock", "wait"], lab.clock.now())
    arms = Arms(xid, {"unlock": lambda: mk_action("lab.unlock"), "wait": lambda: mk_action("wait", Modality.INTERNAL, seconds=3600.0)}, {"unlock": 0.5, "wait": 0.5})
    for i in range(NPER):
        world = LabWorld(dataclasses.replace(base, seed=100 + e), lab.clock)
        world.rng = random.Random(10_000 * e + i)
        collect_lifetime(lab.store, lab.linker, world, weighted_policy(weight, seed=10_000 * e + i), T, seed=10_000 * e + i, candidates_fn=later, arms=arms, tag=f"{e}_{i}")
print("collect", time.time() - t, lab.store.count())
lab.learner.refresh_eligibility(full=True)
print("val0", lab.learner.validate())
t = time.time()
for i in range(1, STEPS + 1):
    r = lab.learner.learn(UpdatePlan(trigger="manual", max_steps=1))[0]
    if i % 50 == 0:
        print(i, round(time.time() - t, 1), r.losses, lab.learner.validate(), r.param_groups)
up = lab.assigner.assign()
print("assign", up.written, up.conservation_error, len(up.matured), len(up.unsupported), up.changes)
for e in range(E):
    ev = lab.assigner.compare_with_experiment(f"x{e}", treatment="unlock", control="wait")
    print(e, round(ev.diff, 2), "+-", round(ev.se, 2), {k: (round(v, 2), round(ev.estimate_se[k], 2)) for k, v in ev.estimates.items()})
sel = lab.assigner.select()
print(sel.default_after, sel.reasons)
print({k: {m: v[m] for m in ("n", "rmse", "mean_sq_z", "sign_agreement", "passes")} for k, v in sel.scores.items()})
