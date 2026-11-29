import sys, time, math
sys.path.insert(0, "cam_live/src")
import torch
from cam_live.predict.world import *
torch.set_num_threads(4)
Dm = 12
def run(n, seed=0, steps=400, prior=1.0, M=5):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(Dm, generator=g) / math.sqrt(Dm)
    e_q = torch.randn(1, Dm, generator=g)
    z = torch.randn(n, 1, Dm, generator=g)
    y = (z[:, 0] @ w).sin() * 2 + 0.3 * torch.randn(n, generator=g)
    torch.manual_seed(seed)
    cfg = WorldConfig(d_model=Dm, hidden=64, n_members=M, n_hazard_bins=4, max_categories=4, prior_scale=prior, seed=seed)
    wh = WorldHeads(cfg)
    opt = torch.optim.Adam(wh.parameters(), lr=3e-3)
    kind = torch.full((1, 1), K_REAL)
    bw = bootstrap_weights([f"r{i}" for i in range(n)], M, seed)
    for step in range(steps):
        idx = torch.randint(0, n, (min(n, 128),), generator=g)
        out = wh(z[idx], e_q.expand(len(idx), 1, Dm), kind.expand(len(idx), 1), torch.full((len(idx), 1), 3600.0, dtype=torch.float64))
        tg = WorldTargets(y[idx, None], torch.ones(len(idx), 1, dtype=torch.bool), torch.zeros(len(idx), 1, dtype=torch.bool))
        loss, met = world_nll(out, tg, member_weights=bw[:, idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        zt = torch.randn(512, 1, Dm, generator=g)
        zo = torch.randn(512, 1, Dm, generator=g) * 1.0 + 4.0
        def ep(zz):
            o = wh(zz, e_q.expand(512, 1, Dm), kind.expand(512, 1), torch.full((512, 1), 3600.0, dtype=torch.float64))
            p = o.predictive()
            return float(p["epistemic_std"].mean()), float(p["aleatoric_std"].mean())
        yt = (zt[:, 0] @ w).sin() * 2
        o = wh(zt, e_q.expand(512, 1, Dm), kind.expand(512, 1), torch.full((512, 1), 3600.0, dtype=torch.float64))
        rmse = float(((o.predictive()["mean"][:, 0, 0] - yt) ** 2).mean().sqrt())
        return ep(zt), ep(zo), rmse
for prior in (0.0, 1.0):
    for n in (16, 64, 256, 2048):
        t0 = time.time()
        r = [run(n, s, prior=prior) for s in range(3)]
        print(prior, n, [(round(a[0], 3), round(b[0], 3), round(c, 3)) for a, b, c in r], round(time.time() - t0, 1))
