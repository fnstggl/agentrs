import sys, math, torch
sys.path.insert(0, "cam_live/docs/verification/repro/pr")
import _common
from cam_live.reward.diagnose import ExperimentConfig, lab_lifetime, make_stack
from cam_live.learning_api import encode_decisions
ec = ExperimentConfig()
model, store, clock, ml = make_stack(5, ec, mix=1.0)
lt, _, _ = lab_lifetime(ml, store, clock, ec, seed=77, update_every=8)
recs = lt.records
ib = ml.inner.build_batch(store, recs, policy_only=True)
for i, x in enumerate(ib.exp_ids):
    r = store.get(x)
    want = math.log(r.decision.probabilities[r.decision.chosen_index])
    print(i, r.decision.chosen_index, int(ib.chosen[i]), float(ib.behaviour_logp[i]), want, len(r.decision.probabilities), int(ib.a_mask[i].sum()))
