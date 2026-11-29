import sys, time, torch, random
sys.path.insert(0, "cam_live/src")
torch.set_num_threads(4)
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.diagnostics.collect import lab_candidates, obs_item
from cam_live.diagnostics.world import LabWorld, lab_task
from cam_live.predict import labdata as L
from cam_live.predict.planner import LatentPlanner
from cam_live.predict.candidates import BackboneProposer
from cam_live.predict.providers import WorldModelLoss, FastPriorLoss, EvaluatorLoss, WorldModelAdapterLoss, EvaluatorAdapterLoss, default_providers
from cam_live.diagnostics.world import LabVerifier
from cam_live.learning_api import encode_decisions, LossProvider
torch.manual_seed(0)
model, heads = L.build(0)
store = MemoryStore()
lts = L.collect(store, range(4), 12)
pl = LatentPlanner(model, heads=heads)
print(pl.measure(store, [lt.records for lt in lts]))
world = LabWorld(L.lab_config(seed=3)); task = lab_task(world)
ctx = [obs_item(o) for o in world.observe()]
cands = lab_candidates(world, random.Random(0))
t = time.time()
out = pl.plan(ctx, task.objective, cands, now=world.clock.now(), deadline=world.t0 + world.cfg.horizon_s, validate=world.validate_action)
print("plan", time.time() - t, out[0])
bp = BackboneProposer(model, max_new_tokens=16)
t = time.time()
r = bp.propose(world.discover_tools(), "\n".join(i.text for i in ctx), objective=task.objective, latent=torch.zeros(1, model.d_model), validate=world.validate_action)
print("propose", time.time() - t, r.stats)
print(r.actions[0])
# providers
ver = LabVerifier(lts[0].world)
provs = default_providers(heads, lambda o: any(LabVerifier(lt.world).check_signature(o) for lt in lts))
print([ (p.name, p.timescale, isinstance(p, LossProvider)) for p in provs])
ev = provs[2]
for lt in lts:
    print(lt.verified.status, ev.add_outcome(lt.verified, deadline=lt.world.t0 + lt.world.cfg.horizon_s, trajectory=lt.records))
recs = [r for lt in lts for r in lt.records][:16]
for p in provs:
    batch = encode_decisions(model, store, recs, with_next=True)
    t = time.time()
    loss, m = p.loss(model, batch, store)
    model.zero_grad()
    if loss is not None: loss.backward()
    print(p.name, None if loss is None else round(float(loss.detach()), 4), round(time.time() - t, 2), {k: round(v, 3) for k, v in model.grad_norms().items()})
