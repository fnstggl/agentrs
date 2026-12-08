"""Checks for Thm 6.1 (projecting the raw gradient does not keep preconditioned steps in the protected
null space unless the preconditioner commutes with the projector), Prop 6.2 (stale momentum leaks
exactly -eta*mu/(1-mu) * (protected part of the buffer)), Prop 6.3 (weight decay: coupled L2 inside Adam
and decoupled AdamW both leak), Thm 6.4 (projecting the final displacement restores the invariant) and
Prop 6.5 (coordinate masks commute with diagonal preconditioners, but zeroed gradients with stale Adam
state still move 'frozen' coordinates; torch skips params whose .grad is None)."""
import numpy as np
from common import check, info, finish, torch_setup

torch = torch_setup()
torch.manual_seed(13)
d, k, n_old = 12, 3, 5
X_old = torch.randn(n_old, d); X_new = torch.randn(40, d); Y_new = torch.randn(40, k)
Y_old = torch.randn(n_old, k)
U, _ = torch.linalg.qr(X_old.T)                     # d x n_old basis of old-input span
Pn = torch.eye(d) - U @ U.T                         # projector onto protected-null space (acts on input dim)


def pretrain(opt_name, steps=100):
    W = torch.zeros(k, d, requires_grad=True)
    opt = {"sgdm": lambda: torch.optim.SGD([W], 0.05, momentum=0.9),
           "adam": lambda: torch.optim.Adam([W], 1e-2),
           "adam_l2": lambda: torch.optim.Adam([W], 1e-2, weight_decay=1e-2),
           "adamw": lambda: torch.optim.AdamW([W], 1e-2, weight_decay=1e-1),
           "sgd": lambda: torch.optim.SGD([W], 0.05)}[opt_name]()
    for _ in range(steps):                          # task 1 training (unprojected)
        l = ((X_old @ W.T - Y_old) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    return W, opt


def task2(W, opt, steps=200, project_final=False):
    ref = (X_old @ W.T).detach().clone()
    for _ in range(steps):
        before = W.detach().clone()
        l = ((X_new @ W.T - Y_new) ** 2).mean(); opt.zero_grad(); l.backward()
        W.grad = W.grad @ Pn                        # project the raw gradient (rows onto null(X_old))
        opt.step()
        if project_final:
            with torch.no_grad():
                W.copy_(before + (W - before) @ Pn)
    return ((X_old @ W.T) - ref).abs().max().item(), l.item()


res = {}
for name in ["sgd", "sgdm", "adam", "adam_l2", "adamw"]:
    W, opt = pretrain(name)
    res[name] = task2(W, opt)
    W, opt = pretrain(name)
    res[name + "+final"] = task2(W, opt, project_final=True)
for key, (dr, l) in res.items():
    info(f"{key:14s}: old-output drift {dr:.2e}, new loss {l:.3f}")
check("T6.1-sgd", "plain SGD + projected gradient: exact", res["sgd"][0], "< 1e-12", res["sgd"][0] < 1e-12)
check("T6.1-adam", "Adam + projected gradient: leaks (diag preconditioner does not commute with P)", res["adam"][0], "> 1e-4",
      res["adam"][0] > 1e-4)
check("P6.3-l2", "Adam(weight_decay) + projected gradient: L2 term added inside optimizer leaks", res["adam_l2"][0], "> 1e-4",
      res["adam_l2"][0] > 1e-4)
check("P6.3-w", "AdamW + projected gradient: decoupled decay shrinks protected weights", res["adamw"][0], "> 1e-4",
      res["adamw"][0] > 1e-4)
check("P6.2", "SGD-momentum with task-1 buffer + projected gradient: leaks", res["sgdm"][0], "> 1e-4", res["sgdm"][0] > 1e-4)
okf = all(res[n + "+final"][0] < 1e-12 for n in ["sgd", "sgdm", "adam", "adam_l2", "adamw"])
check("T6.4", "all optimizers + final-displacement projection: exact", max(res[n + "+final"][0] for n in ["sgdm", "adam", "adam_l2", "adamw"]),
      "< 1e-12", okf)

# Prop 6.2 exact leakage formula for heavy-ball momentum
W, opt = pretrain("sgdm")
buf = opt.state[W]["momentum_buffer"].clone(); W0 = W.detach().clone()
for _ in range(2000):
    l = ((X_new @ W.T - Y_new) ** 2).mean(); opt.zero_grad(); l.backward(); W.grad = W.grad @ Pn; opt.step()
leak = (W.detach() - W0) @ (U @ U.T)
pred = -0.05 * 0.9 / (1 - 0.9) * buf @ (U @ U.T)
check("P6.2b", "momentum leakage into protected space == -eta*mu/(1-mu) * buf_t0 U U^T", float((leak - pred).abs().max()),
      "< 1e-10", (leak - pred).abs().max().item() < 1e-10)

# Thm 6.1 commutation criterion: random diagonal D commutes with P iff P is coordinate-aligned
D = torch.diag(torch.rand(d) + 0.1)
Pmask = torch.diag((torch.arange(d) >= 4).double())
check("T6.1-comm", "diag D: ||DP-PD|| for subspace projector vs coordinate mask",
      f"subspace {(D@Pn-Pn@D).norm():.2e}, mask {(D@Pmask-Pmask@D).norm():.1e}", "subspace > 1e-3, mask == 0",
      (D @ Pn - Pn @ D).norm() > 1e-3 and (D @ Pmask - Pmask @ D).norm() == 0)
# descent property of P D P
g = torch.randn(d, 100); Dd = torch.rand(d, 100) + 0.01
desc = (g * (Pn @ (Dd * (Pn @ g)))).sum(0)
check("T6.4b", "projected-preconditioned step -P D P g is a descent direction (g.PDPg >= 0)", float(desc.min()), ">= 0",
      desc.min() >= -1e-12)

# Prop 6.5: mask-freezing with stale Adam state
Wm = torch.nn.Parameter(torch.randn(k, d)); optm = torch.optim.Adam([Wm], 1e-2)
for _ in range(50):
    l = ((X_old @ Wm.T - Y_old) ** 2).mean(); optm.zero_grad(); l.backward(); optm.step()
frozen_cols = slice(0, 4)
ref = Wm.detach()[:, frozen_cols].clone()
for _ in range(50):
    l = ((X_new @ Wm.T - Y_new) ** 2).mean(); optm.zero_grad(); l.backward()
    Wm.grad[:, frozen_cols] = 0.0                    # "freeze" by zeroing gradient entries
    optm.step()
moved = (Wm.detach()[:, frozen_cols] - ref).abs().max().item()
check("P6.5a", "zeroed gradient + stale Adam moments: 'frozen' coordinates still move", moved, "> 1e-4", moved > 1e-4)
A = torch.nn.Parameter(torch.randn(k, 4)); Bp = torch.nn.Parameter(torch.randn(k, d - 4))
opt2 = torch.optim.Adam([A, Bp], 1e-2, weight_decay=1e-2)
for _ in range(20):
    l = ((X_old @ torch.cat([A, Bp], 1).T - Y_old) ** 2).mean(); opt2.zero_grad(); l.backward(); opt2.step()
refA = A.detach().clone()
for _ in range(50):
    l = ((X_new @ torch.cat([A, Bp], 1).T - Y_new) ** 2).mean(); opt2.zero_grad(set_to_none=True); l.backward()
    A.grad = None                                    # genuinely excluded from the step
    opt2.step()
check("P6.5b", "grad=None (torch skips the parameter, incl. weight decay): bitwise frozen", bool(torch.equal(A.detach(), refA)),
      "True", torch.equal(A.detach(), refA))
finish()
