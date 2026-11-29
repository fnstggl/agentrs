import sys, time, torch
sys.path.insert(0, "cam_live/src")
torch.set_num_threads(int(sys.argv[1]))
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.predict import labdata as L
from cam_live.predict.providers import WorldModelLoss, FastPriorLoss
model, heads = L.build(0)
store = MemoryStore()
lts = L.collect(store, range(6), 16)
wm, fp = WorldModelLoss(heads), FastPriorLoss(heads)
t = time.time()
L.train(model, [wm, fp], store, L.lifetime_sampler(lts, 3, 8, eligible=wm.eligible), 12)
print("threads", sys.argv[1], "s/step", (time.time() - t) / 12)
