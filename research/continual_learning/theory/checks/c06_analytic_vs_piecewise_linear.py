"""Checks for Thm 2.6 (analytic networks: exact preservation on an open input set => function unchanged
everywhere, so no new learning) and Prop 2.7 (piecewise-linear / gated networks: exact preservation on
a region together with genuine change elsewhere is possible).

Numerical illustration (first-order, linearised): for a perturbation direction delta we measure
  a(delta) = max_{x in grid[-1,1]} |J(x) delta|   (change on the protected region)
  b(delta) = |J(3) delta|                          (change at a new input x=3)
and trace the best achievable b for decreasing a (ridge-penalised optimum). For tanh, b -> 0 as a -> 0;
for ReLU, b stays bounded away from 0 with a == 0. Then a fully nonlinear ReLU check: a new unit that
is inactive on [-1,1] fits a new target at x=3 with bitwise-identical outputs on 10^5 points of [-1,1]."""
import numpy as np
from common import check, info, finish, torch_setup

torch = torch_setup()
torch.manual_seed(5)
sizes = [(1, 16), (16, 16), (16, 1)]
P = sum(i * o + o for i, o in sizes)


def make_f(act):
    def f(theta, x):
        h = x; k = 0
        for li, (i, o) in enumerate(sizes):
            W = theta[k:k + i * o].reshape(o, i); k += i * o
            b = theta[k:k + o]; k += o
            h = h @ W.T + b
            if li < len(sizes) - 1:
                h = act(h)
        return h.squeeze(-1)
    return f


grid = torch.linspace(-1, 1, 400).unsqueeze(1)
x3 = torch.tensor([[3.0]])
theta = torch.randn(P)
theta[:16] = torch.linspace(0.5, 1.5, 16)                 # first-layer weights > 0
theta[16:32] = -torch.linspace(-4, 4, 16) * theta[:16]      # kinks of layer-1 units spread over [-4,4]
res = {}
for name, act in [("tanh", torch.tanh), ("relu", torch.relu)]:
    f = make_f(act)
    Jg = torch.autograd.functional.jacobian(lambda t: f(t, grid), theta)     # (400,P)
    J3 = torch.autograd.functional.jacobian(lambda t: f(t, x3), theta)[0]    # (P,)
    curve = []
    for tau in [1e2, 1e0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10]:
        M = torch.eye(P) + Jg.T @ Jg / tau
        dl = torch.linalg.solve(M, J3); dl = dl / dl.norm()
        curve.append(((Jg @ dl).abs().max().item(), (J3 @ dl).abs().item()))
    res[name] = curve
    info(f"{name}: (max change on [-1,1], change at x=3) for unit-norm delta: "
         + ", ".join(f"({a:.1e},{b:.2e})" for a, b in curve))
bs = [b for _, b in res["tanh"]]
check("T2.6-num", "tanh: best change at x=3 is non-increasing as protected-region change a -> 0 (consistent with T2.6)",
      f"b: {bs[0]:.2f} -> {bs[-1]:.2f}", "monotone non-increasing", all(bs[i + 1] <= bs[i] * (1 + 1e-9) for i in range(len(bs) - 1)))
info("CAVEAT (EMP-ours): T2.6 is an exact statement with no useful quantitative robustness here: a change of "
     f"{res['tanh'][-1][0]:.0e} on [-1,1] coexists with a change of {res['tanh'][-1][1]:.1f} at x=3 (unit-norm delta, first order).")
check("P2.7", "ReLU (piecewise-linear): change at x=3 stays O(1) with zero change on [-1,1]",
      f"b={res['relu'][-1][1]:.2e} at a={res['relu'][-1][0]:.1e}", "a<1e-8 and b > 1e-2",
      res["relu"][-1][0] < 1e-8 and res["relu"][-1][1] > 1e-2)

# fully nonlinear exact check: ReLU net + new unit inactive on [-1,1]
f = make_f(torch.relu)
xs = torch.rand(100000, 1) * 2 - 1
base = f(theta, xs)
target3 = f(theta, x3).item() + 1.7
# new unit: c * relu(w x + b) with w=1, b=-1.5 -> pre-activation <= -0.5 on [-1,1]
c = (target3 - f(theta, x3).item()) / max(3.0 - 1.5, 1e-12)


def g(x):
    return f(theta, x) + c * torch.relu(x.squeeze(-1) - 1.5)


same = torch.equal(g(xs), base)
check("P2.7b", "ReLU expansion with unit inactive on [-1,1]: outputs on 1e5 points bitwise identical, new target hit",
      f"bitwise={same}, err@3={abs(g(x3).item()-target3):.1e}", "True, < 1e-12", same and abs(g(x3).item() - target3) < 1e-12)
finish()
