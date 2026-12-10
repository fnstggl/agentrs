"""Diagnostic: how well does each candidate region test separate tasks? For task A's region (conformal alpha on
A's calibration split), report the fraction of task B validation inputs that fall INSIDE R_A ("false claim"),
for rotation pairs at several angle gaps and permutation pairs. Coverage of A's own validation inputs is ~1-alpha."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alab, numpy as np, torch, torch.nn.functional as F
from dni.lab import data as D
from dni.lab.streams import _rotate

d = D.load("mnist")
rng = np.random.default_rng(5)
itr = rng.choice(len(d["y_train"]), 1000, replace=False); iva = rng.choice(len(d["y_val"]), 400, replace=False)
def task(tr):
    f = (lambda x: _rotate(x, tr[1])) if tr[0] == "rot" else (lambda x: x[:, tr[1]])
    x = alab.to_tensor(f(d["x_train"][itr]), "mnist"); xv = alab.to_tensor(f(d["x_val"][iva]), "mnist")
    return x, torch.tensor(d["y_train"][itr]), xv, torch.tensor(d["y_val"][iva])

def col_feats(x, y, epochs=10):
    net = alab.MLPColumn(784, 100, 10, 0); opt = torch.optim.Adam(net.parameters(), 1e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        for b in alab.batches(len(y), 64, g):
            loss = F.cross_entropy(net.head(net.h1(x[b]), []), y[b]); opt.zero_grad(); loss.backward(); opt.step()
    return net

class FeatRegion:
    """class-conditional Gaussian (shared covariance) Mahalanobis in a frozen feature map, min over classes."""
    def __init__(self, phi, xf, yf, xc, alpha):
        with torch.no_grad():
            H = phi(xf).double(); self.phi = phi
            self.mu = torch.stack([H[yf == c].mean(0) for c in range(10)])
            R = H - self.mu[yf]; C = R.T @ R / len(H) + 1e-3 * torch.eye(H.shape[1], dtype=torch.double)
            self.P = torch.linalg.inv(C)
            dc = self.dist(xc); m = len(dc); r = int(np.ceil((m + 1) * (1 - alpha)))
            self.tau = float(np.sort(dc.numpy())[min(r, m) - 1])
    def dist(self, x):
        with torch.no_grad():
            H = self.phi(x).double()
            diff = H[:, None, :] - self.mu[None]
            return torch.einsum("ncd,de,nce->nc", diff, self.P, diff).min(1).values
    def s(self, x): return self.dist(x) / self.tau

gaps = [5, 10, 20, 45, 90, 180]
for alpha in (0.01, 0.05):
    print(f"--- alpha={alpha}")
    xA, yA, xvA, yvA = task(("rot", 0.0))
    net = col_feats(xA, yA)
    regs = {f"ppca{k}": alab.Region(xA[200:], xA[:200], k=k, alpha=alpha) for k in (10, 50, 150)}
    regs["feat_h1"] = FeatRegion(net.h1, xA[200:], yA[200:], xA[:200], alpha)
    regs["feat_logit"] = FeatRegion(lambda x: net.head(net.h1(x), []), xA[200:], yA[200:], xA[:200], alpha)
    print("own-val coverage:", {k: round(float((r.s(xvA) <= 1).float().mean()), 3) for k, r in regs.items()})
    for gp in gaps:
        _, _, xvB, yvB = task(("rot", float(gp)))
        with torch.no_grad():
            accA = float((net.head(net.h1(xvB), []).argmax(1) == yvB).float().mean())
        print(f"rot gap {gp:3d}: old-col acc on B {accA:.3f} | inside R_A:",
              {k: round(float((r.s(xvB) <= 1).float().mean()), 3) for k, r in regs.items()})
    _, _, xvP, _ = task(("perm", np.random.default_rng(1).permutation(784)))
    print("perm      : inside R_A:", {k: round(float((r.s(xvP) <= 1).float().mean()), 3) for k, r in regs.items()})
