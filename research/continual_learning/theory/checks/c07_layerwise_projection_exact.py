"""Checks for Thm 3.4 (layer-wise input-space projection, i.e. GPM with complete bases, gives EXACT
preservation of old outputs on the stored old inputs for feed-forward nets, for any number of steps)
versus Prop 2.4 (Jacobian/OGD projection is first-order only); capacity comparison of the two feasible
sets; failure of exactness for (i) truncated bases (energy threshold), (ii) inputs merely in the span of
old inputs, (iii) Adam with only the gradient projected; repair by projecting the final displacement."""
import numpy as np
from common import check, info, finish, torch_setup

torch = torch_setup()
torch.manual_seed(7)
dims = [16, 32, 32, 2]
X_old = torch.randn(10, 16); X_new = torch.randn(10, 16)
Y_new = torch.randn(10, 2) * 2


def init():
    return [torch.randn(o, i + 1) / np.sqrt(i + 1) for i, o in zip(dims[:-1], dims[1:])]  # last column = bias


def forward(Ws, x, keep=False):
    h = x; hs = []
    for l, W in enumerate(Ws):
        ha = torch.cat([h, torch.ones(h.shape[0], 1)], 1)
        hs.append(ha)
        h = ha @ W.T
        if l < len(Ws) - 1:
            h = torch.tanh(h)
    return (h, hs) if keep else h


W0 = init()
# "train" task 1 a bit with plain GD so the old function is non-trivial
Y_old = torch.randn(10, 2)
Ws = [W.clone().requires_grad_(True) for W in W0]
for _ in range(300):
    l = ((forward(Ws, X_old) - Y_old) ** 2).mean()
    gs = torch.autograd.grad(l, Ws)
    Ws = [(W - 0.1 * g).detach().requires_grad_(True) for W, g in zip(Ws, gs)]
Wstar = [W.detach().clone() for W in Ws]
out_old, Hs = forward(Wstar, X_old, keep=True)


def bases(Hs, energy=1.0):
    Ms = []
    for H in Hs:
        U, S, _ = torch.linalg.svd(H.T, full_matrices=False)  # columns span the layer-input space
        if energy >= 1.0:
            r = int((S > 1e-10 * S[0]).sum())
        else:
            c = torch.cumsum(S ** 2, 0) / (S ** 2).sum(); r = int((c < energy).sum()) + 1
        Ms.append(U[:, :r])
    return Ms


Ms = bases(Hs)
ranks = [M.shape[1] for M in Ms]
gpm_free = sum(o * (i + 1 - r) for i, o, r in zip(dims[:-1], dims[1:], ranks))
P = sum(o * (i + 1) for i, o in zip(dims[:-1], dims[1:]))
flat = lambda Ws: torch.cat([W.reshape(-1) for W in Ws])


def unflat(v):
    out, k = [], 0
    for W in Wstar:
        out.append(v[k:k + W.numel()].reshape(W.shape)); k += W.numel()
    return out


J = torch.autograd.functional.jacobian(lambda v: forward(unflat(v), X_old).reshape(-1), flat(Wstar))
ogd_rank = int(torch.linalg.matrix_rank(J))
info(f"P={P}; layer-input ranks={ranks}; GPM free dims={gpm_free}; OGD free dims={P - ogd_rank} (rank J={ogd_rank})")
check("T3.4-cap", "GPM feasible set is a strict subspace of OGD's: free dims GPM < OGD", f"{gpm_free} < {P - ogd_rank}",
      "strict", gpm_free < P - ogd_rank)
_, Svals, Vh = torch.linalg.svd(J, full_matrices=False)
Bj = Vh[: ogd_rank].T


def train(mode, steps=3000, lr=0.05, Ms=Ms, opt_name="sgd", project_final=False):
    Ws = [W.clone() for W in Wstar]
    params = [W.clone().requires_grad_(True) for W in Ws]
    opt = torch.optim.Adam(params, 1e-2) if opt_name == "adam" else None
    for _ in range(steps):
        l = ((forward(params, X_new) - Y_new) ** 2).mean()
        gs = torch.autograd.grad(l, params)
        if mode == "gpm":
            gs = [g - (g @ M) @ M.T for g, M in zip(gs, Ms)]
        elif mode == "ogd":
            gv = flat(gs); gv = gv - Bj @ (Bj.T @ gv); gs = unflat(gv)
        if opt is None:
            with torch.no_grad():
                for p_, g in zip(params, gs):
                    p_ -= lr * g
        else:
            before = [p_.detach().clone() for p_ in params]
            for p_, g in zip(params, gs):
                p_.grad = g.clone()
            opt.step()
            if project_final:      # project the final displacement of the step onto the feasible set
                with torch.no_grad():
                    for p_, b, M in zip(params, before, Ms):
                        dlt = p_ - b
                        p_.copy_(b + dlt - (dlt @ M) @ M.T)
    Wf = [p_.detach() for p_ in params]
    drift = (forward(Wf, X_old) - out_old).abs().max().item()
    new_loss = ((forward(Wf, X_new) - Y_new) ** 2).mean().item()
    return drift, new_loss, Wf


d_gpm, l_gpm, W_gpm = train("gpm")
d_ogd, l_ogd, _ = train("ogd")
d_none, l_none, _ = train("none")
info(f"drift on old inputs / new loss: GPM {d_gpm:.2e}/{l_gpm:.2e}, OGD {d_ogd:.2e}/{l_ogd:.2e}, none {d_none:.2e}/{l_none:.2e}")
check("T3.4", "layer-wise (GPM, complete bases) projected SGD, 3000 steps lr .05: old outputs preserved exactly",
      d_gpm, "< 1e-11 (fp only)", d_gpm < 1e-11)
check("P2.4-ogd", "OGD (complete Jacobian basis), same run: drift is nonzero (second order)", d_ogd, "> 1e-6", d_ogd > 1e-6)
dv = flat(W_gpm) - flat(Wstar)
check("T3.4-sub", "GPM displacement lies in null(J_old) (GPM subset of OGD feasible set)",
      float((J @ dv).abs().max() / dv.norm()), "< 1e-10", ((J @ dv).abs().max() / dv.norm()).item() < 1e-10)
Ms97 = bases(Hs, energy=0.97)
d97, _, _ = train("gpm", Ms=Ms97)
check("T3.4-trunc", "GPM with truncated bases (energy 0.97): exactness lost", d97, "> 1e-6", d97 > 1e-6)
X_span = torch.randn(5, 10) @ X_old       # inputs in the linear span of old inputs (not affine span)
X_aff = torch.softmax(torch.randn(5, 10), 1) @ X_old   # affine combinations (bias column consistent)
d_span = (forward(W_gpm, X_aff) - forward(Wstar, X_aff)).abs().max().item()
check("T3.4-span", "inputs in the affine span of old inputs (not stored): NOT preserved beyond layer 1", d_span,
      "> 1e-6 (preservation is only on stored inputs)", d_span > 1e-6)
d_adam, _, _ = train("gpm", opt_name="adam", steps=1000)
d_adam_fix, l_adam_fix, _ = train("gpm", opt_name="adam", steps=1000, project_final=True)
check("T6.1-gpm", "GPM + Adam with only the gradient projected: exactness lost", d_adam, "> 1e-6", d_adam > 1e-6)
check("T6.3-gpm", "GPM + Adam with final displacement projected: exact again", f"drift={d_adam_fix:.1e}, new loss={l_adam_fix:.1e}",
      "drift < 1e-11", d_adam_fix < 1e-11)
finish()
