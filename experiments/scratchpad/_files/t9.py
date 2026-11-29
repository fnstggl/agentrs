import sys, time, torch, cProfile, pstats
sys.path.insert(0, "cam_live/src")
torch.set_num_threads(1)
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.predict import labdata as L
from cam_live.predict.providers import WorldModelLoss, FastPriorLoss
from cam_live.learning_api import encode_decisions
model, heads = L.build(0)
store = MemoryStore()
lts = L.collect(store, range(6), 16)
wm, fp = WorldModelLoss(heads), FastPriorLoss(heads)
samp = L.lifetime_sampler(lts, 3, 8, eligible=wm.eligible)
recs = samp(0)
for name, fn in (("encode", lambda: encode_decisions(model, store, recs, with_next=True)),):
    t = time.time(); b = fn(); print(name, time.time() - t)
for p in (wm, fp):
    b = encode_decisions(model, store, recs, with_next=True)
    t = time.time(); l, m = p.loss(model, b, store); t1 = time.time() - t
    t = time.time(); l.backward(); print(p.name, "loss", t1, "backward", time.time() - t, {k: v for k, v in m.items() if k.startswith(("world_n", "fast_prior_n"))})
pr = cProfile.Profile(); pr.enable()
L.train(model, [wm, fp], store, samp, 4)
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
