"""Checks for Prop 2.4 / Thm 2.5 (Jacobian null-space constraints are first-order only):
 (1) explicit 2-parameter counterexample f(0)=u*v (old), f(1)=u (new): projected GD with the stale
     Jacobian destroys the old output completely (1 -> 0) while every step is in null(J_old);
     re-linearised projection follows the level set uv=1 and the discretisation error is O(eta);
 (2) the second-order bound |f_i(th)-f_i(th*)| <= 1/2 sup||Hess f_i|| ||th-th*||^2 (tight in (1));
 (3) a tanh MLP trained with stale-Jacobian OGD: old-output drift scales like D^2 and obeys the bound."""
import numpy as np
from common import check, info, finish, torch_setup

# ---------- (1) closed-form counterexample
def run(relin, eta, steps=200000, tol=1e-10):
    u, v = 1.0, 1.0
    n_stale = np.array([1.0, -1.0]) / np.sqrt(2)
    for _ in range(steps):
        g = np.array([u - 2.0, 0.0])                    # grad of 1/2 (u-2)^2
        n = np.array([u, -v]) / np.hypot(u, v) if relin else n_stale
        step = -eta * (g @ n) * n
        u, v = u + step[0], v + step[1]
        if abs(u - 2.0) < tol:
            break
    return u, v


u, v = run(False, 0.01)
check("C2.4a", "stale-Jacobian projected GD on uv-model: new task solved, old output u*v", f"u={u:.6f}, uv={u*v:.2e}",
      "u->2 and uv -> 0 (total forgetting)", abs(u - 2) < 1e-6 and abs(u * v) < 1e-5)
D2 = (u - 1) ** 2 + (v - 1) ** 2
check("C2.4b", "second-order bound 1/2*||Hess||*D^2 (||Hess(uv)||=1) is tight here", f"|uv-1|={abs(u*v-1):.6f}, bound={0.5*D2:.6f}",
      "equal to 1e-5", abs(abs(u * v - 1) - 0.5 * D2) < 1e-5)
errs = []
for eta in [0.1, 0.05, 0.025, 0.0125]:
    u, v = run(True, eta)
    errs.append(abs(u * v - 1))
info(f"re-linearised projection: |uv-1| at convergence for eta=0.1,0.05,0.025,0.0125: {[f'{e:.3e}' for e in errs]}")
rates = [errs[i] / errs[i + 1] for i in range(3)]
check("T2.5", "re-linearised (current-Jacobian) projection: old-output error O(eta) (halving eta halves error)",
      f"ratios={[f'{r:.2f}' for r in rates]}", "ratios in [1.6, 2.4]", all(1.6 <= r <= 2.4 for r in rates))
u, v = run(True, 0.0125)
check("T2.5b", "level set contains the exact zero-forgetting solution (u,v)=(2,1/2)", f"u={u:.5f}, v={v:.5f}",
      "|v-0.5|<1e-2", abs(v - 0.5) < 1e-2)

# ---------- (3) tanh MLP with stale OGD
torch = torch_setup()
torch.manual_seed(3)
sizes = [(1, 12), (12, 12), (12, 1)]
P = sum(i * o + o for i, o in sizes)


def f(theta, x):
    h = x; k = 0
    for li, (i, o) in enumerate(sizes):
        W = theta[k:k + i * o].reshape(o, i); k += i * o
        b = theta[k:k + o]; k += o
        h = h @ W.T + b
        if li < len(sizes) - 1:
            h = torch.tanh(h)
    return h.squeeze(-1)


xo = torch.linspace(-1, 1, 6).unsqueeze(1); yo = torch.sin(3 * xo.squeeze())
xn = torch.linspace(-0.9, 1.1, 6).unsqueeze(1); yn = -torch.sin(3 * xn.squeeze())  # strongly conflicting
th = (0.7 * torch.randn(P)).requires_grad_(True)
opt = torch.optim.LBFGS([th], lr=1, max_iter=3000, tolerance_grad=1e-13, tolerance_change=1e-16,
                        line_search_fn="strong_wolfe")


def cl():
    opt.zero_grad(); l = ((f(th, xo) - yo) ** 2).mean(); l.backward(); return l


for _ in range(5):
    opt.step(cl)
ths = th.detach().clone()
J = torch.autograd.functional.jacobian(lambda t: f(t, xo), ths)   # (6, P)
Uj, Sj, Vh = torch.linalg.svd(J, full_matrices=False)
B = Vh[Sj > 1e-10 * Sj[0]].T                                     # basis of row space of J (OGD memory)
th = ths.clone()
Ds, devs = [], []
for t in range(3000):
    thr = th.clone().requires_grad_(True)
    l = ((f(thr, xn) - yn) ** 2).mean(); g, = torch.autograd.grad(l, thr)
    g = g - B @ (B.T @ g)                                         # OGD projection (stale)
    th = th - 0.05 * g
    if t < 200 or t % 50 == 49:
        Ds.append((th - ths).norm().item()); devs.append((f(th, xo) - f(ths, xo)).abs().max().item())
Ds, devs = np.array(Ds), np.array(devs)
info(f"stale OGD: D range {Ds[0]:.3f}..{Ds[-1]:.3f}, old drift range {devs[0]:.2e}..{devs[-1]:.2e}, "
     f"new loss {l.item():.3e}")
sel = (Ds < 0.3) & (devs > 1e-12)
info(f"early phase: {sel.sum()} points with D<0.3; D in [{Ds[sel].min():.3g},{Ds[sel].max():.3g}]")
sl = np.polyfit(np.log(Ds[sel]), np.log(devs[sel]), 1)[0]
check("P2.4-mlp", "stale OGD on tanh MLP: log(old drift) vs log(D) slope (early phase)", float(sl),
      "approx 2 (in [1.7, 2.3]), D<0.3", 1.7 <= sl <= 2.3)
Delta = th - ths
betas = []
for i in range(xo.shape[0]):
    m = 0.0
    for s in np.linspace(0, 1, 11):
        H = torch.autograd.functional.hessian(lambda t: f(t, xo[i:i + 1])[0], ths + s * Delta)
        m = max(m, torch.linalg.matrix_norm(H, ord=2).item())
    betas.append(m)
bound = 0.5 * np.array(betas) * Delta.norm().item() ** 2
actual = (f(th, xo) - f(ths, xo)).abs().numpy()
check("P2.4-bound", "per-old-point drift <= 1/2 sup_seg||Hess f_i|| ||Delta||^2", f"max actual/bound={np.max(actual/bound):.3f}",
      "<= 1", np.all(actual <= bound + 1e-12))
check("P2.4-first", "stale OGD keeps J_old*Delta == 0 exactly (first-order invariant)",
      float((J @ Delta).abs().max()), "< 1e-10", (J @ Delta).abs().max().item() < 1e-10)
finish()
