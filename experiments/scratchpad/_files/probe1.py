import sys, time, dataclasses
sys.path.insert(0, "cam_live/src")
import torch
torch.set_num_threads(4)
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model
from cam_live.predict.policy import CandidatePolicy, PolicyConfig
from cam_live.diagnostics.world import LabWorld, LabConfig
from cam_live.diagnostics.collect import LabCollector, uniform_policy, verified_return
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.learning_api import encode_decisions
cfg = CamLiveConfig.debug()
t=time.time(); model = build_model(cfg); print("build", time.time()-t, model.count_parameters()["experiential_breakdown"])
pol = CandidatePolicy(PolicyConfig(d_model=model.d_model, hidden=64)); model.register_head("policy", pol)
store = MemoryStore()
base = LabConfig(n_channels=4, horizon_s=2*86400, target=20, budget=60, mean_delay_s=(600., 7200.), outcome_horizon_s=6*3600.)
col = LabCollector(store, max_context=40)
t=time.time()
lts=[]
for i in range(20):
    w = LabWorld(dataclasses.replace(base, seed=i))
    lts.append(col.run(w, uniform_policy(i), 16, seed=i))
print("collect 20 lifetimes", time.time()-t, [ (lt.verified.status, lt.verified.value, len(lt.records)) for lt in lts])
recs = lts[0].records
t=time.time(); b = encode_decisions(model, store, recs, with_next=True, grad=False); print("encode 16 (cold)", time.time()-t, b.b.shape, b.e_a.shape)
t=time.time(); b = encode_decisions(model, store, lts[1].records, with_next=True, grad=False); print("encode 16 (lt2)", time.time()-t)
t=time.time(); b = encode_decisions(model, store, lts[1].records, with_next=True, grad=False); print("encode 16 (warm)", time.time()-t)
t=time.time()
for r in lts[2].records:
    bb = encode_decisions(model, store, [r], grad=False)
print("encode one at a time x16", time.time()-t)
print(recs[0].decision.chosen.render()); print([c.action.render() for c in recs[0].decision.candidates][:12])
print(len(recs[0].context_item_refs), len(recs[-1].context_item_refs))
