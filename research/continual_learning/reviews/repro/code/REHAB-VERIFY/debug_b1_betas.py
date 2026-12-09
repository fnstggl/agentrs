"""REHAB-VERIFY: locate the one rejected transaction whose rollback left a deep-state difference (stress seed 3)."""
import random, sys
sys.path.insert(0, '.')
import indep_b1 as V
import torch
from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig
from rehab_b.operator import FnValidator, Verdict
from rehab_b.sim import Sim
wc, cc = WorldConfig(), CamConfig()
L = CamLearner(wc, cc, seed=3, ema=True)
S = Sim(L, RehabWorld(wc, 3), 3, mode="governed", validate_every=8)
rej = FnValidator("verify_reject", post_fn=lambda op, tx: Verdict(False, "x"))
for name, pw in list(S.op.pathways.items()):
    S.op.declare(name + "__vrej", pw.write_set + ("rng:torch",), pw.validators + [rej])
rs = random.Random(777)
orig = Sim.call
state = {"n": 0, "done": False}
def show(tag):
    for gi, g in enumerate(L.optimizers["experiential"].param_groups):
        print(tag, gi, {k: (type(v).__name__, repr(v)) for k, v in g.items() if k != "params"})
def call(self, pathway, fn, *a, evidence=None, **kw):
    if rs.random() >= 0.3 or state["done"]:
        return orig(self, pathway, fn, *a, evidence=evidence, **kw)
    b = V.full_digest(self.L, self)
    if pathway == "per_decision":
        show("before")
    tx = self.op.apply(pathway + "__vrej", fn, *a, evidence=evidence, **kw)
    d = V.diff(b, V.full_digest(self.L, self))
    state["n"] += 1
    if d:
        print("REJECTION", state["n"], pathway, d[:6]); show("after"); state["done"] = True
    return tx.result
S.call = call.__get__(S, Sim)
S.run([0, 1, 2, 3], 32)
