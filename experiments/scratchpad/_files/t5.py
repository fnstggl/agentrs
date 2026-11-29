import sys, os, tempfile, json, pathlib
sys.path.insert(0, "/workspace/camlive/cam_live/src"); sys.path.insert(0, "/workspace/camlive/cam_live/tests/credit")
import torch
torch.set_num_threads(1)
from conftest import make_lab
from cam_live.config import CamLiveConfig
from cam_live.credit.learner import LearnerSettings
from cam_live.credit.labkit import lab_eval_fn
from cam_live.credit.retention import evaluate_families, measure_forgetting
from cam_live.diagnostics.world import LabConfig
from cam_live.learning_api import UpdatePlan
cfg = CamLiveConfig.debug()
lab = make_lab(pathlib.Path(tempfile.mkdtemp()), n_worlds=10, cfg=cfg, credit=False, lab_cfg=LabConfig(n_channels=4, family="lab/A", target=30), settings=LearnerSettings.from_cfg(cfg, val_fraction=0.3))
L = lab.learner
ev = lab_eval_fn(lab.world, lab.policy)
L.learn(UpdatePlan(trigger="t", max_steps=3))
held = [r.exp_id for r in lab.store.all() if L.is_validation(r)]
base = evaluate_families(lab.model, lab.store, {"A": held}, ev)
print(base["A"].summary(), L.validate())
L.provider("world").weight = -1.0
L.lr.update({g: 3e-3 for g in L.lr})
for i in range(12):
    r = L.learn(UpdatePlan(trigger="t", max_steps=1))[0]
    rep = measure_forgetting(lab.model, lab.store, base, ev)["A"]
    print(i, r.losses, r.param_groups, r.grad_norms, round(rep["nll_change"], 4), rep["nll_after"], L.validate(), json.loads(r.notes).get("skipped"))
