"""L2 prediction queries with an exact, evaluator-side verifier on one L2 development world (seed_used taken from the
PUBLISHED development manifest evidence/raw/L2-CD-dev-20261208/M4-thermal-L2-train.json; never sealed).
Predictors see only LearnerQueryBatch (own observation histories + own action plan); truth is computed by forking
the true world and stepping it with the reference backend."""
import json, sys, time
import numpy as np
from crucible6.env.pool import generator_source_hash
from crucible6.gen import l2
from crucible6.evalx.l2 import evaluate as EV, predictors as PR, rollout as RO, intake as IN
from crucible6.evalx.l2.isolation import LearnerQueryBatch

MAN = "/tmp/claude-0/clr-repos/c6-e44b251e/crucible6/evidence/raw/L2-CD-dev-20261208/M4-thermal-L2-train.json"
man = json.load(open(MAN))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
print(json.dumps({"generator_source_hash_now": generator_source_hash()[:12], "manifest": man["generator_source_hash"][:12],
                  "l2_source_hash_now": l2.l2_source_hash()[:12], "manifest_l2": man["l2_source_hash"][:12]}))
cfg = l2.family_config_l2("M4-thermal-L2")
P_, S_ = [], []
for su in man["seeds_used"][:n]:
    t0 = time.process_time()
    p, s0, rep, used = l2.generate_admitted_l2(cfg, su, max_tries=1)
    print(json.dumps({"seed_used": su, "admitted_first_try": used == su, "l2_admit_cpu_s": round(time.process_time() - t0, 1),
                      "target": int(rep["l2"]["target"])}), flush=True)
    P_.append(p); S_.append(s0)


class SpyPredictor:
    """A learner-side predictor: records what it is given (to show nothing hidden crosses)."""
    name = "spy"
    def __init__(self): self.seen = set()
    def covers(self, cells): return True
    def predict(self, batch):
        assert isinstance(batch, LearnerQueryBatch)
        self.seen |= {f"{k}:{getattr(batch, k).dtype}{list(getattr(batch, k).shape)}" if k != "h" else f"h={batch.h}"
                      for k in batch.FIELDS}
        return PR.UniformPredictor().predict(batch)


spy = SpyPredictor()
preds = {"uniform": PR.UniformPredictor(), "persistence": PR.PersistencePredictor(), "spy": spy}
t0 = time.process_time()
res = EV.evaluate_P(cfg, P_, S_, [f"dev-{i}" for i in range(len(P_))], preds, select_seed=12345)
tP = time.process_time() - t0
summ = res["summary"]
print(json.dumps({"P_cpu_s": round(tP, 1), "n_queries": res["timing"]["n_queries"],
                  "summary_keys": sorted(summ)[:12]}), flush=True)
print(json.dumps({"primary": summ["primary"], "predictors": summ["predictors"], "counts": summ["counts"], "n_discriminating": summ["n_discriminating"]}, default=str)[:2500])
print("spy saw:", sorted(spy.seen))
rec = res["records"][0]
print("one evaluator-only record:", json.dumps({k: rec[k] for k in rec if k != "ll_entries"}, default=str)[:600])
t0 = time.process_time()
I = EV.evaluate_I(cfg, P_, S_, {"random": lambda wi: RO.RandomActor(cfg, 7 + wi), "wait": lambda wi: IN.WaitActor(cfg)}, T=512)
print(json.dumps({"I_cpu_s": round(time.process_time() - t0, 1),
                  "I": {k: {kk: v[kk] for kk in ("n_agent_episodes", "I", "intake_all", "react_ok", "ticks_alive")} for k, v in I.items()}}))
