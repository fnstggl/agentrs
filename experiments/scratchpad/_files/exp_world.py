import sys, time, math
sys.path.insert(0, "cam_live/src")
import torch
from cam_live.predict.world import *
from cam_live.predict import dists as D
torch.set_num_threads(4)
torch.manual_seed(0)
Dm = 16
g = torch.Generator().manual_seed(0)
A = 6
E_A = torch.randn(A, Dm, generator=g)
lam = torch.tensor([2.0, 5.0, 0.5, 12.0, 8.0, 1.0])
tau = torch.tensor([3600.0, 86400.0, 7200.0, 2*86400.0, 1800.0, 43200.0])
HOR = torch.tensor([1800.0, 3600.0, 6*3600.0, 86400.0, 3*86400.0])
e_q = torch.randn(1, Dm, generator=g)

def make(n, gen):
    a = torch.randint(0, A, (n,), generator=gen)
    b = torch.randn(n, Dm, generator=gen)
    z = (E_A[a] + 0.1 * b)[:, None]          # [n,1,D]
    h = HOR[torch.randint(0, len(HOR), (n,), generator=gen)]
    mu = lam[a] * (1 - torch.exp(-h / tau[a]))
    y = torch.poisson(mu, generator=gen)
    return a, z, h, mu, y

a, z, h, mu, y = make(4000, g)
cfg = WorldConfig(d_model=Dm, hidden=64, n_members=3, n_hazard_bins=6, max_categories=4)
wh = WorldHeads(cfg)
opt = torch.optim.Adam(wh.parameters(), lr=3e-3)
t0 = time.time()
kind = torch.full((1, 1), K_COUNT)
for step in range(600):
    idx = torch.randint(0, 4000, (128,), generator=g)
    out = wh(z[idx], e_q.expand(128, 1, Dm), kind.expand(128, 1), h[idx, None].double())
    tg = WorldTargets(y[idx, None], torch.ones(128, 1, dtype=torch.bool), torch.zeros(128, 1, dtype=torch.bool))
    loss, met = world_nll(out, tg)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0: print(step, met)
print("time", time.time() - t0)
# grid eval
with torch.no_grad():
    aa = torch.arange(A).repeat_interleave(len(HOR)); hh = HOR.repeat(A)
    out = wh(E_A[aa][:, None], e_q.expand(len(aa), 1, Dm), kind.expand(len(aa), 1), hh[:, None].double())
    pm = out.predictive()
    true = lam[aa] * (1 - torch.exp(-hh / tau[aa]))
    pred = pm["mean"][:, 0, 0]
    print(torch.stack([true, pred, pm["epistemic_std"][:,0,0], pm["aleatoric_std"][:,0,0]], 1))
    rel = ((pred - true).abs() / (true + 0.5)).mean()
    print("rel", rel, "corr", torch.corrcoef(torch.stack([true, pred]))[0, 1])
