import sys, time, dataclasses
sys.path.insert(0, "cam_live/src")
import torch
torch.set_num_threads(4)
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model
from cam_live.diagnostics.world import LabWorld, LabConfig
from cam_live.diagnostics.collect import LabCollector, uniform_policy
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.learning_api import encode_decisions
cfg = CamLiveConfig.debug()
model = build_model(cfg)
store = MemoryStore()
base = LabConfig(n_channels=4, horizon_s=2*86400, target=20, budget=60, mean_delay_s=(600., 7200.), outcome_horizon_s=6*3600.)
col = LabCollector(store, max_context=40)
lt = col.run(LabWorld(dataclasses.replace(base, seed=3)), uniform_policy(3), 16, seed=3)
b = encode_decisions(model, store, lt.records, with_next=True, grad=False)
r = lt.records[5]
names = [c.action.operation + str(c.action.arguments) for c in r.decision.candidates]
ea = b.e_a[5][:len(names)]
ean = torch.nn.functional.normalize(ea, dim=-1)
print(names)
print((ean @ ean.T).round(decimals=2))
z = b.z[5][:len(names)]; zn = torch.nn.functional.normalize(z, dim=-1); print((zn@zn.T).round(decimals=2))
bn = torch.nn.functional.normalize(b.b, dim=-1); print("b cos across steps", (bn@bn.T)[0].round(decimals=2))
print("b vs b_next cos", torch.nn.functional.cosine_similarity(b.b, b.b_next).round(decimals=3))
print({k: v.shape for k, v in model.exp.trunk.named_parameters()})
