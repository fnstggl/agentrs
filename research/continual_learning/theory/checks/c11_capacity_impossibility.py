"""Checks for Thm 5.2 (fixed linear readout over d fixed features: joint residual k(n-d)sigma^2 for n>d
generic targets; fitting fact d+1 exactly forces old-output change >= |r|/|c|, attained), Thm 5.3
(width-1 ReLU net: tasks {(-1,0),(0,1)} then {(1,0)}: every parameter has SSE >= 1/2 and max error
>= 1/2 on the union; width 2 fits exactly) and Prop 5.4 (P-parameter locally Lipschitz model, nk > P:
generic targets cannot be interpolated)."""
import numpy as np
from common import check, info, finish, rng, torch_setup

R = rng(11)
# ---- Thm 5.2
d, k, n, sig = 20, 3, 50, 1.0
resid = []
for _ in range(2000):
    Phi = R.normal(size=(n, d)); Y = sig * R.normal(size=(n, k))
    W = np.linalg.lstsq(Phi, Y, rcond=None)[0]
    resid.append(((Phi @ W - Y) ** 2).sum())
m = np.mean(resid); se = np.std(resid) / np.sqrt(len(resid))
check("T5.2a", "joint LS residual with n>d generic targets: E = k(n-d)sigma^2", f"{m:.2f} +- {se:.2f}", f"== {k*(n-d)}",
      abs(m - k * (n - d)) < 4 * se)
Phid = R.normal(size=(d, d)); Wd = np.linalg.solve(Phid, R.normal(size=(d, k)))   # first d facts fit exactly
phi = R.normal(size=d); y = R.normal(size=k); r = y - Wd.T @ phi
c = np.linalg.solve(Phid.T, phi)
# minimal old-output change: min ||Phid dW||_F s.t. phi^T dW = r^T  -> E = c r^T / |c|^2
E = np.outer(c, r) / (c @ c); dW = np.linalg.solve(Phid, E)
fits = np.abs(phi @ (Wd + dW) - y).max()
check("T5.2b", "fitting fact d+1 exactly: min old-output change ||E||_F == |r|/|c| (attained)",
      f"|E|={np.linalg.norm(E):.4f}, |r|/|c|={np.linalg.norm(r)/np.linalg.norm(c):.4f}, new-fact err={fits:.1e}",
      "equal, err < 1e-10", abs(np.linalg.norm(E) - np.linalg.norm(r) / np.linalg.norm(c)) < 1e-12 and fits < 1e-10)
# any other exact-fit update changes old outputs at least as much
worst_ratio = np.inf
for _ in range(1000):
    Ez = R.normal(size=(d, k)); Ez -= np.outer(c, c @ Ez) / (c @ c)     # component that keeps c^T E fixed
    E2 = E + Ez
    worst_ratio = min(worst_ratio, np.linalg.norm(E2) / np.linalg.norm(E))
check("T5.2c", "every other exact-fit update has larger old change (min ratio over 1000 random)", float(worst_ratio), ">= 1",
      worst_ratio >= 1 - 1e-12)

# ---- Thm 5.3 width-1 ReLU
xs = np.array([-1.0, 0.0, 1.0]); ys = np.array([0.0, 1.0, 0.0])
th = R.normal(size=(2_000_000, 4)) * 3
f = th[:, 0:1] * np.maximum(th[:, 1:2] * xs + th[:, 2:3], 0) + th[:, 3:4]
sse = ((f - ys) ** 2).sum(1); mx = np.abs(f - ys).max(1)
torch = torch_setup()
best_sse, best_mx = sse.min(), mx.min()
torch.manual_seed(0)
p = torch.randn(300, 4, requires_grad=True)            # 300 independent runs (Adam is elementwise)
opt = torch.optim.Adam([p], 0.05)
X = torch.tensor(xs); Yt = torch.tensor(ys)
for _ in range(1500):
    out = p[:, :1] * torch.relu(p[:, 1:2] * X + p[:, 2:3]) + p[:, 3:4]
    l = ((out - Yt) ** 2).sum(); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad():
    out = p[:, :1] * torch.relu(p[:, 1:2] * X + p[:, 2:3]) + p[:, 3:4]
    best_sse = min(best_sse, ((out - Yt) ** 2).sum(1).min().item()); best_mx = min(best_mx, (out - Yt).abs().max(1).values.min().item())
check("T5.3", "width-1 ReLU on {-1->0, 0->1, 1->0}: min SSE >= 1/2 and min max-error >= 1/2 (2e6 random + 300 Adam runs)",
      f"min SSE={best_sse:.6f}, min maxerr={best_mx:.6f}", ">= 0.5 - 1e-9", best_sse >= 0.5 - 1e-9 and best_mx >= 0.5 - 1e-9)
f_tight = 0.5 - 0.5 * np.maximum(-xs, 0)
check("T5.3-tight", "bound attained: f(x)=1/2-1/2 relu(-x) has SSE exactly 1/2", float(((f_tight - ys) ** 2).sum()), "== 0.5",
      abs(((f_tight - ys) ** 2).sum() - 0.5) < 1e-15)
f2 = np.maximum(xs + 1, 0) - 2 * np.maximum(xs, 0)
check("T5.3-exp", "width-2 ReLU fits the union exactly (expansion resolves it)", float(np.abs(f2 - ys).max()), "== 0",
      np.abs(f2 - ys).max() == 0)

# ---- Prop 5.4: P=4 params, n=6 generic targets -> never interpolated
xs6 = np.linspace(-1, 1, 6)
Y6 = torch.tensor(R.normal(size=(5, 1, 6)))                # 5 random target vectors x 100 inits each
torch.manual_seed(1)
p = torch.randn(5, 100, 4, requires_grad=True); opt = torch.optim.Adam([p], 0.05)
X = torch.tensor(xs6)
for _ in range(3000):
    out = p[..., :1] * torch.relu(p[..., 1:2] * X + p[..., 2:3]) + p[..., 3:4]
    l = ((out - Y6) ** 2).sum(); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad():
    out = p[..., :1] * torch.relu(p[..., 1:2] * X + p[..., 2:3]) + p[..., 3:4]
    best_all = ((out - Y6) ** 2).sum(-1).min(1).values.tolist()
info(f"P=4, n=6 random targets: best SSE per target vector {[f'{b:.3f}' for b in best_all]}")
check("P5.4", "4-parameter model never interpolates 6 generic targets", f"min over trials {min(best_all):.3f}", "> 1e-3",
      min(best_all) > 1e-3)
finish()
