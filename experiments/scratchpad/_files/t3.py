import sys, time, os, tempfile, json
sys.path.insert(0, "/workspace/camlive/cam_live/src")
import torch
torch.set_num_threads(4)
from cam_live.credit.labkit import *
from cam_live.credit.learner import LearnerSettings
from cam_live.config import CamLiveConfig
from cam_live.diagnostics.world import LabConfig
from cam_live.learning_api import UpdatePlan
d = tempfile.mkdtemp()
cfg = CamLiveConfig.debug()
lr = float(sys.argv[1]) if len(sys.argv) > 1 else 3e-4
cfg.optim.lr_experiential = lr; cfg.optim.lr_heads = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
lab = build_lab(os.path.join(d, "s.sqlite"), cfg, credit=False, bridge=False, settings=LearnerSettings.from_cfg(cfg, val_batch=256, val_fraction=0.2))
t=time.time()
lts = collect_family(lab.store, lab.linker, LabConfig(n_channels=4), 60, 10, seed=1, clock=lab.clock)
print("collect", time.time()-t, lab.store.count())
plan = lab.learner.poll()
lab.learner.refresh_eligibility(full=True)
print("counts", lab.store.count(loss="world"), lab.store.count(loss="val:world"))
print(0, lab.learner.validate())
t=time.time()
for i in range(1, 101):
    r = lab.learner.learn(UpdatePlan(trigger="manual", max_steps=1))[0]
    if i % 25 == 0:
        print(i, round(time.time()-t,1), lab.learner.validate(), r.losses, json.loads(r.notes)["metrics"]["world"].get("nll_count"))


for i in range(10):
    lab.learner.learn(UpdatePlan(trigger="manual", max_steps=1))


