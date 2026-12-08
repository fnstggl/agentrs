"""Check for Prop. 1.2 / 1.3 (FORGETTING_THEORY.md section 1):
  L_old(th + D) - L_old(th) = g_old^T D + 1/2 D^T H_old D + R3,  |R3| = O(|D|^3)
and the Gauss-Newton split H = (2/n) J^T J + (2/n) sum_i r_i Hess f_i for squared loss,
so at a zero-residual old optimum the 2nd-order term equals the mean squared functional change
(to 2nd order)."""
from common import check, info, finish, torch_setup

torch = torch_setup()
torch.manual_seed(0)

sizes = [(1, 16), (16, 16), (16, 1)]
P = sum(i * o + o for i, o in sizes)


def f(theta, x):  # x: (n,1)
    h = x
    k = 0
    for li, (i, o) in enumerate(sizes):
        W = theta[k:k + i * o].reshape(o, i); k += i * o
        b = theta[k:k + o]; k += o
        h = h @ W.T + b
        if li < len(sizes) - 1:
            h = torch.tanh(h)
    return h.squeeze(-1)


x_old = torch.linspace(-2, 2, 12).unsqueeze(1)
x_new = torch.linspace(-2, 2, 12).unsqueeze(1) + 0.07
th0 = 0.5 * torch.randn(P)
# old targets realisable by a "teacher" so a zero-residual optimum exists
teacher = 0.8 * torch.randn(P)
y_old = f(teacher, x_old).detach()
y_new = torch.sin(3 * x_new.squeeze()).detach()


def L_old(t):
    return ((f(t, x_old) - y_old) ** 2).mean()


def L_new(t):
    return ((f(t, x_new) - y_new) ** 2).mean()


th = th0.clone().requires_grad_(True)
opt = torch.optim.LBFGS([th], lr=1, max_iter=4000, tolerance_grad=1e-14, tolerance_change=1e-16,
                        history_size=50, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    l = L_old(th)
    l.backward()
    return l


for _ in range(5):
    opt.step(closure)
th_star = th.detach().clone()
info(f"P={P}, L_old(theta*)={L_old(th_star).item():.3e}")

g_old = torch.autograd.functional.jacobian(L_old, th_star)
H_old = torch.autograd.functional.hessian(L_old, th_star)
g_new = torch.autograd.functional.jacobian(L_new, th_star)

# 1) Taylor remainder scaling along the SGD direction of the NEW task and along random directions
dirs = {"sgd_new": -g_new / g_new.norm()}
for s in range(3):
    d = torch.randn(P)
    dirs[f"rand{s}"] = d / d.norm()
ok_all = True
for name, d in dirs.items():
    ratios = []
    for eps in [1e-1, 5e-2, 2.5e-2, 1.25e-2]:
        D = eps * d
        actual = (L_old(th_star + D) - L_old(th_star)).item()
        first = (g_old @ D).item()
        second = 0.5 * (D @ H_old @ D).item()
        R3 = actual - first - second
        ratios.append(abs(R3) / eps ** 3)
    # R3/eps^3 should stay bounded (approach a constant) as eps -> 0
    ok = max(ratios[1:]) <= 2.0 * max(ratios[0], 1e-12) + 1e-6
    ok_all &= ok
    info(f"dir={name}: |R3|/eps^3 = {[f'{r:.3g}' for r in ratios]}")
check("P1.2", "Taylor remainder |R3|/|D|^3 bounded as |D|->0 (4 directions)", "see INFO", "ratio non-increasing within 2x", ok_all)

# 2) first-order interference term for one SGD step of size eta on the new task
eta = 1e-4
D = -eta * g_new
info(f"|D|={D.norm():.3e}")
pred1 = -(eta * g_old @ g_new).item()
actual = (L_old(th_star + D) - L_old(th_star)).item()
second = 0.5 * (D @ H_old @ D).item()
check("P1.2b", "one SGD step: dL_old == -eta g_old.g_new + 1/2 D'HD + O(eta^3)",
      f"actual={actual:.3e} first={pred1:.3e} second={second:.3e}", "|actual-first-second| <= 2*1.4*|D|^3 (const from P1.2)",
      abs(actual - pred1 - second) <= 2 * 1.4 * D.norm().item() ** 3)
info(f"at a (near-)optimum g_old ~ 0: |g_old|={g_old.norm():.2e}; forgetting is then dominated by curvature term")

# 3) Gauss-Newton split at the old optimum
J = torch.autograd.functional.jacobian(lambda t: f(t, x_old), th_star)  # (n, P)
n = x_old.shape[0]
GN = (2.0 / n) * J.T @ J
resid = (f(th_star, x_old) - y_old)
rel = (H_old - GN).norm() / H_old.norm()
check("P1.3", "zero-residual optimum: H_old == (2/n) J^T J (Gauss-Newton)", float(rel), "rel diff < 1e-5",
      rel.item() < 1e-5)
# second-order term == mean squared functional change to leading order
d = torch.randn(P); d = 1e-3 * d / d.norm()
func_change = ((f(th_star + d, x_old) - f(th_star, x_old)) ** 2).mean().item()
quad = 0.5 * (d @ H_old @ d).item()
check("P1.3b", "1/2 D'H D == mean_i (f_i(th+D)-f_i(th))^2 at zero-residual optimum", f"{quad:.4e} vs {func_change:.4e}",
      "rel diff < 1e-2", abs(quad - func_change) <= 1e-2 * func_change)
finish()
