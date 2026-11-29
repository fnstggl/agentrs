import sys, time, os, tempfile, json
sys.path.insert(0, "/workspace/camlive/cam_live/src")
import torch
torch.set_num_threads(4)
from cam_live.credit.labkit import *
from cam_live.credit.learner import LearnerSettings
from cam_live.diagnostics.world import LabConfig
from cam_live.learning_api import UpdatePlan
d = tempfile.mkdtemp()
t=time.time()
lab = build_lab(os.path.join(d, "s.sqlite"), settings=None, bridge=True)
print("build", time.time()-t, lab.model.count_parameters()["by_group"])
t=time.time()
lts = collect_family(lab.store, lab.linker, LabConfig(n_channels=4), 10, 8, seed=1, clock=lab.clock)
print("collect", time.time()-t, lab.store.count(), "retrain", lab.store.retrain_count(), "links", len(lab.store.links()))
plan = lab.learner.poll()
print("trigger", lab.learner.trigger_state, plan and (plan.trigger, plan.max_steps, len(plan.exp_ids)))
t=time.time()
print("val0", lab.learner.validate())
recs = lab.learner.learn(plan)
print("learn", time.time()-t)
for r in recs:
    n = json.loads(r.notes)
    print(r.timescale, r.trigger, r.losses, r.param_groups, r.grad_norms, r.weight_delta, r.prediction_change, r.credit_changes, {k: n.get(k) for k in ("experiential_share","balance_scale","skipped","flag","rows","strata")})
print("val1", lab.learner.validate())
t=time.time()
for i in range(10):
    recs = lab.learner.learn(UpdatePlan(trigger="manual", max_steps=1))
print("10 updates", time.time()-t, [r.timescale for r in recs], lab.learner.counters)
print("val2", lab.learner.validate())
r = lab.learner.history[-1]; n=json.loads(r.notes); print(r.timescale, r.losses, r.param_groups, r.weight_delta, n.get("adapter_grad_norm"), n.get("guard"), n.get("skipped"))
r = lab.learner.history[-2]; n=json.loads(r.notes); print(r.timescale, r.losses, r.param_groups, n.get("experiential_share"), n.get("balance_scale"))
rec = lab.store.get(lts[0].exp_ids[0]); print(rec.credit, rec.credit_uncertainty)
print(lab.assigner.last and (lab.assigner.last.written, lab.assigner.last.conservation_error, len(lab.assigner.last.matured), list(lab.assigner.last.withheld.items())[:2], list(lab.assigner.last.unsupported.items())[:2]))
