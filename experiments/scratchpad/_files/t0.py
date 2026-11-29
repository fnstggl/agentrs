import sys, time, torch
sys.path.insert(0, "cam_live/src")
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model
from cam_live.diagnostics.collect import LabCollector, uniform_policy
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.diagnostics.world import LabWorld, LabConfig
from cam_live.learning_api import encode_decisions, matured_outcomes
torch.set_num_threads(4)
cfg = CamLiveConfig.debug()
t=time.time(); model = build_model(cfg); print("build", time.time()-t, model.count_parameters()["by_group"])
store = MemoryStore()
col = LabCollector(store)
t=time.time()
lt = col.run(LabWorld(LabConfig(seed=1)), uniform_policy(1), 24, seed=1)
print("collect", time.time()-t, len(lt.records), lt.verified.status, lt.verified.value)
recs = lt.records
print([ (r.decision.chosen.operation, len(r.context_item_refs), len(matured_outcomes(r))) for r in recs][:12])
t=time.time(); batch = encode_decisions(model, store, recs[:16], with_next=True); print("encode16", time.time()-t, batch.z.shape, batch.h.shape)
t=time.time(); batch = encode_decisions(model, store, recs[:16], with_next=True); print("encode16 again", time.time()-t)
print(recs[3].decision.chosen.render())
its = store.items(recs[10].context_item_refs)
for it in its[:16]: print(it.kind, it.text[:60], [(q.name,q.value) for q in it.quantities][:3])
