import sys, time, dataclasses
sys.path.insert(0, "cam_live/src")
import torch
torch.set_num_threads(4)
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model
from cam_live.nn.api import GROUP_REWARD
from cam_live.predict.policy import CandidatePolicy, PolicyConfig
from cam_live.diagnostics.world import LabWorld, LabConfig
from cam_live.diagnostics.collect import LabCollector, uniform_policy
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.learning_api import encode_decisions
from cam_live.reward.inner import PolicyImprovementLoss, InnerConfig, GroupClip
from cam_live.reward.intrinsic import IntrinsicReward
from cam_live.reward.meta import MetaGradient, QueryData, finite_difference, flat
cfg = CamLiveConfig.debug()
model = build_model(cfg)
pol = model.register_head("policy", CandidatePolicy(PolicyConfig(d_model=model.d_model, hidden=64)))
rew = model.register_head("reward", IntrinsicReward(model.d_model, d_hidden=48, d_life=16), group=GROUP_REWARD)
store = MemoryStore()
base = LabConfig(n_channels=4, horizon_s=2*86400, target=20, budget=60, mean_delay_s=(600., 7200.), outcome_horizon_s=6*3600.)
col = LabCollector(store, max_context=40)
lt = col.run(LabWorld(dataclasses.replace(base, seed=3)), uniform_policy(3), 16, seed=3)
prov = PolicyImprovementLoss(model, pol, rew)
prov.mixer.mix = 0.0
t=time.time(); mixed = prov.reward_step(store, lt.records); print("reward_step 16", time.time()-t, [round(float(m.total[0]),3) for m in mixed][:6], lt.records[0].reward_version)
ib = prov.build_batch(store, lt.records[:8]); print(ib.n, ib.segments, ib.gamma, ib.r_boot, ib.signal_mask.sum(0))
ibq = prov.build_batch(store, lt.records[8:], policy_only=True)
# provider path
batch = encode_decisions(model, store, lt.records[:8], with_next=True, grad=True)
L, m = prov.loss(model, batch, store); print("provider loss", float(L), m)
L2 = prov.functional(prov.subset.live(), rew.psi(), ib, detach_reward=True); print("functional (cached)", float(L2))
# float64 meta gradient
D = torch.float64
ib64, ibq64 = ib.to(D), ibq.to(D)
theta = prov.subset.snapshot(D)
psi = {k: v.detach().clone().to(D).requires_grad_(True) for k, v in rew.psi().items()}
U = torch.randn(ibq64.n, dtype=D, generator=torch.Generator().manual_seed(1))
for K in (1, 2, 4):
    mg = MetaGradient(prov.inner_loss, prov.logp, inner_lr=0.05, K=K, grad_transform=GroupClip({"policy.": 1.0, "trunk.": 1.0}))
    t=time.time()
    tr = mg.inner_update(theta, psi, [ib64], create_graph=True)
    res = mg.meta_gradient(tr, QueryData(batch=ibq64, utility=U, baseline=0.0), "on_policy")
    dt=time.time()-t
    def obj(p):
        with torch.enable_grad():
            t2 = mg.inner_update(theta, p, [ib64], create_graph=False)
            return float(mg.outer_surrogate(t2.detached(), QueryData(batch=ibq64, utility=U, baseline=0.0)).surrogate)
    g = flat(res.grads)
    gen = torch.Generator().manual_seed(0); coords = torch.randperm(g.numel(), generator=gen)[:40].tolist()
    fd = finite_difference(obj, {k: v.detach() for k, v in psi.items()}, eps=1e-5, coords=coords)
    rel = float((fd[coords]-g[coords]).norm()/g[coords].norm())
    print(K, "rel err", rel, "grad norm", res.grad_norm, "time", dt, {k: float(v.norm()) for k, v in res.grads.items()})
