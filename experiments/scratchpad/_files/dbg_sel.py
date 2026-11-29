import sys, torch, json
sys.path.insert(0, "src"); sys.path.insert(0, "tests/credit")
import test_simple_select as t
from cam_live.credit.rudder import ReturnDecomposer
from cam_live.credit.simple import arm_difference
torch.manual_seed(0)
ctx, act, G, x, probs = t._world()
n = x.shape[0]; T = t.T
mask, matured = torch.ones(n, T, dtype=torch.bool), torch.ones(n, dtype=torch.bool)
for steps, lr, dm in ((400, 3e-3, 32), (1200, 3e-3, 32), (1200, 1e-3, 64)):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    dec = ReturnDecomposer(x.shape[-1], d_model=dm); dec.fit_scale(G, matured)
    opt = torch.optim.Adam(dec.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, n, (128,), generator=gen)
        loss, _ = dec.loss(x[i], mask[i], G[i], matured[i])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    red = dec.redistribute(x, mask, G, matured)
    out = []
    for c in range(t.N_CTX):
        s = ctx == c
        b_, a_ = s & (act[:, 1] == 1), s & (act[:, 1] == 0)
        m = arm_difference(G[b_].tolist(), G[a_].tolist())
        d = arm_difference(red.diff[:, 1][b_].tolist(), red.diff[:, 1][a_].tolist())
        out.append((t.EFFECT[c], round(m.diff, 3), round(m.se, 3), round(d.diff, 3), round(d.se, 4)))
    print(steps, lr, dm, out)
