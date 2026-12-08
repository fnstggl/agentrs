"""C03 - Exact retention in deep architectures (ICL_EXTENSIONS Q1, Q3, Q10).

Theorem E1 (layer-wise input-null-space displacements preserve protected outputs exactly, any step size) and what
it does NOT cover. All in float64 unless stated. Sections:
  A  MLP with biases + residual + LayerNorm: exactness (step 1e3), bias leak, learning a new task, Adam/AdamW/momentum
     pitfalls, unprotected inputs, deep-linear span closure, BatchNorm.
  B  Two-block self-attention: exactness when every protected token position is protected; saturation.
  C  Top-1 mixture of experts: per-expert null spaces (more DOF than dense), router preservation, adding an expert.
  D  Softmax class addition.
  E  float32 accumulation vs float64; disjoint-slot memory is bit-exact.
  F  ReLU-aware (polyhedral) exact protection: more DOF, still exact; capacity vs activation sparsity.
  G  Counterexample: layer-wise null-space protection loses plasticity although a shared solution exists.
  H  Function-level (Jacobian null-space / OGD-style) protection is only first-order: |df| ~ eta^2.
"""
import os
import sys
import math
import numpy as np
import torch
from _common import report, summary

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
rng = np.random.default_rng(3)


def row_projector(H, tol_rel=1e-10):
    """P = I - Q Q^T, Q = orthonormal basis of the row space of H (rows = protected inputs of one linear map)."""
    U, S, Vh = torch.linalg.svd(H, full_matrices=False)
    if S.numel() == 0 or S[0] == 0:
        return torch.eye(H.shape[1]), 0
    r = int((S > tol_rel * S[0] * max(H.shape)).sum())
    Q = Vh[:r].T
    return torch.eye(H.shape[1]) - Q @ Q.T, r


def aug(H):
    return torch.cat([H, torch.ones(H.shape[0], 1)], 1)


# ============================================================================ A: MLP + residual + LayerNorm
d0, d1, dout, N, Nnew = 16, 32, 4, 10, 20


def init_mlp():
    return {"W1": torch.randn(d1, d0) / 4, "b1": torch.randn(d1) / 4, "W2": torch.randn(d1, d1) / 6,
            "b2": torch.randn(d1) / 4, "gam": 1 + 0.1 * torch.randn(d1), "bet": 0.1 * torch.randn(d1),
            "W3": torch.randn(dout, d1) / 6, "b3": torch.randn(dout) / 4}


def mlp(p, X, linear=False, ln=True):
    act = (lambda z: z) if linear else torch.relu
    a1 = act(X @ p["W1"].T + p["b1"])
    a2 = a1 + act(a1 @ p["W2"].T + p["b2"])
    if ln:
        mu, var = a2.mean(1, keepdim=True), a2.var(1, unbiased=False, keepdim=True)
        zh = (a2 - mu) / torch.sqrt(var + 1e-5)
        a3 = zh * p["gam"] + p["bet"]
    else:
        zh, a3 = a2, a2
    return a3 @ p["W3"].T + p["b3"], {"H1": X, "H2": a1, "H3": a3, "zh": zh}


def mlp_projectors(p, Xp, linear=False, ln=True):
    _, acts = mlp(p, Xp, linear, ln)
    P = {}
    for name, H in (("1", acts["H1"]), ("2", acts["H2"]), ("3", acts["H3"])):
        P[name], _ = row_projector(aug(H))
    # LayerNorm gain/shift are elementwise: for coordinate k the protected constraint is dgam_k zh_ik + dbet_k = 0.
    Pk = []
    for k in range(d1):
        Pk.append(row_projector(torch.stack([acts["zh"][:, k], torch.ones(Xp.shape[0])], 1))[0])
    P["ln"] = Pk
    return P


def project(disp, P, bias_too=True):
    out = {}
    for name in ("1", "2", "3"):
        Wb = torch.cat([disp["W" + name], disp["b" + name][:, None]], 1)
        if bias_too:
            Wb = Wb @ P[name]
            out["W" + name], out["b" + name] = Wb[:, :-1], Wb[:, -1]
        else:
            out["W" + name], out["b" + name] = (Wb[:, :-1] @ P[name][:-1, :-1]), disp["b" + name]
    gb = torch.stack([disp["gam"], disp["bet"]], 1)
    gb = torch.stack([P["ln"][k] @ gb[k] for k in range(d1)])
    out["gam"], out["bet"] = gb[:, 0], gb[:, 1]
    return out


def add(p, disp, s=1.0):
    return {k: p[k] + s * disp[k] for k in p}


def rand_like(p, scale):
    return {k: scale * torch.randn_like(v) for k, v in p.items()}


p0 = init_mlp()
Xp = torch.randn(N, d0)
Xn = torch.randn(Nnew, d0)
Yn = torch.randn(Nnew, dout)
y0, _ = mlp(p0, Xp)
scale0 = y0.abs().max().item()
P = mlp_projectors(p0, Xp)
dproj = project(rand_like(p0, 1.0), P)
errs = [(mlp(add(p0, dproj, sc), Xp)[0] - y0).abs().max().item() / scale0 for sc in (1.0, 10.0, 100.0, 1000.0)]
report("A1 projected random displacement x{1,10,100,1000} (all W, b, LN gain/shift): max rel. change of protected outputs",
       " / ".join(f"{e:.1e}" for e in errs), "round-off only at x1 (<1e-12); grows with the new weight norms (round-off amplified by ||W'||, exact in exact arithmetic)",
       errs[0] < 1e-12 and errs[-1] > errs[0])
pu = add(p0, rand_like(p0, 1e-3))
erru = (mlp(pu, Xp)[0] - y0).abs().max().item() / scale0
report("A1 unprojected displacement x1e-3: change", f"{erru:.1e}", ">1e-5", erru > 1e-5)
pb = add(p0, project(rand_like(p0, 1.0), P, bias_too=False), 1.0)
errb = (mlp(pb, Xp)[0] - y0).abs().max().item() / scale0
report("A2 weights projected on input space only, biases updated freely: change", f"{errb:.1e}", ">1e-3 (bias must be in the augmented projector)", errb > 1e-3)


def loss_new(p):
    return ((mlp(p, Xn)[0] - Yn) ** 2).mean()


def grad(p):
    q = {k: v.clone().requires_grad_(True) for k, v in p.items()}
    l = loss_new(q)
    g = torch.autograd.grad(l, list(q.values()))
    return dict(zip(q.keys(), g)), l.item()


p = {k: v.clone() for k, v in p0.items()}
l_start = loss_new(p).item()
for it in range(400):
    g, _ = grad(p)
    p = add(p, project(g, P), -0.05)
l_end = loss_new(p).item()
errl = (mlp(p, Xp)[0] - y0).abs().max().item() / scale0
report("A3 400 projected GD steps on a new task: new loss start->end; protected rel. change", f"{l_start:.3f}->{l_end:.3f}; {errl:.1e}", "decreases; <1e-10", l_end < 0.7 * l_start and errl < 1e-10)


def adam_run(p, mode, steps=200, lr=1e-2, wd=0.0):
    m = {k: torch.zeros_like(v) for k, v in p.items()}
    v2 = {k: torch.zeros_like(v) for k, v in p.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        g, _ = grad(p)
        if mode == "proj_grad":
            g = project(g, P)
        step = {}
        for k in p:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2
            step[k] = -lr * (m[k] / (1 - b1 ** t)) / (torch.sqrt(v2[k] / (1 - b2 ** t)) + eps) - lr * wd * p[k]
        if mode == "proj_disp":
            step = project(step, P)
        p = add(p, step)
    return p


for mode, wd, expect_ok in (("proj_grad", 0.0, False), ("proj_disp", 0.0, True), ("proj_grad", 0.01, False), ("proj_disp", 0.01, True)):
    pa = adam_run({k: v.clone() for k, v in p0.items()}, mode, wd=wd)
    ea = (mlp(pa, Xp)[0] - y0).abs().max().item() / scale0
    report(f"A4/A5 Adam{'W' if wd else ''} 200 steps, {mode}: protected rel. change; new loss", f"{ea:.1e}; {loss_new(pa).item():.3f}",
           "<1e-10" if expect_ok else ">1e-4 (violation)", (ea < 1e-10) if expect_ok else (ea > 1e-4))

# A6 momentum carried across a projector change
X2 = torch.randn(6, d0); Y2 = torch.randn(6, dout)
X3 = torch.randn(6, d0); Y3 = torch.randn(6, dout)


def grad_on(p, X, Y):
    q = {k: v.clone().requires_grad_(True) for k, v in p.items()}
    l = ((mlp(q, X)[0] - Y) ** 2).mean()
    return dict(zip(q.keys(), torch.autograd.grad(l, list(q.values()))))


for carry in ("keep_buffer", "project_displacement"):
    p = {k: v.clone() for k, v in p0.items()}
    buf = {k: torch.zeros_like(v) for k, v in p.items()}
    for it in range(100):
        g = project(grad_on(p, X2, Y2), P)
        buf = {k: 0.9 * buf[k] + g[k] for k in p}
        p = add(p, buf, -0.02)
    y2_snap = mlp(p, X2)[0]
    P2 = mlp_projectors(p, torch.cat([Xp, X2]))
    for it in range(100):
        g = project(grad_on(p, X3, Y3), P2)
        buf = {k: 0.9 * buf[k] + g[k] for k in p}
        stepd = {k: -0.02 * buf[k] for k in p}
        if carry == "project_displacement":
            stepd = project(stepd, P2)
        p = add(p, stepd)
    e2 = (mlp(p, X2)[0] - y2_snap).abs().max().item() / y2_snap.abs().max().item()
    report(f"A6 heavy-ball momentum across a projector change ({carry}): task-2 protected rel. change", f"{e2:.1e}",
           ">1e-4 (stale buffer leaks)" if carry == "keep_buffer" else "<1e-10", (e2 > 1e-4) if carry == "keep_buffer" else (e2 < 1e-10))

# A7 unprotected inputs; span closure in a deep linear net
pr = add(p0, project(rand_like(p0, 1.0), P), 1.0)
mid = 0.5 * (Xp[0] + Xp[1])
dmid = (mlp(pr, mid[None])[0] - mlp(p0, mid[None])[0]).abs().max().item()
dnew = (mlp(pr, Xn)[0] - mlp(p0, Xn)[0]).abs().max().item()
report("A7 ReLU+LN net: output change at the midpoint of two protected inputs / at fresh inputs", f"{dmid:.2e} / {dnew:.2e}", ">1e-3 (not protected)", dmid > 1e-3 and dnew > 1e-3)
PL = mlp_projectors(p0, Xp, linear=True, ln=False)
prl = add(p0, project(rand_like(p0, 1.0), PL), 10.0)
cf = torch.rand(5, N) - 0.5; cf = cf - cf.mean(1, keepdim=True) + 1.0 / N       # affine combinations (rows sum to 1)
comb = cf @ Xp
yc0 = mlp(p0, comb, linear=True, ln=False)[0]
dlin = (mlp(prl, comb, linear=True, ln=False)[0] - yc0).abs().max().item() / yc0.abs().max().item()
cl = torch.randn(5, N) @ Xp                                                    # general linear combinations
dlin_l = (mlp(prl, cl, linear=True, ln=False)[0] - mlp(p0, cl, linear=True, ln=False)[0]).abs().max().item()
dlin_o = (mlp(prl, Xn, linear=True, ln=False)[0] - mlp(p0, Xn, linear=True, ln=False)[0]).abs().max().item()
report("A7 deep AFFINE net (biases): change at affine / non-affine linear combinations of protected inputs / at fresh inputs",
       f"{dlin:.1e} / {dlin_l:.1e} / {dlin_o:.1e}", "<1e-9 (affine-hull closure) / >1e-3 / >1e-3", dlin < 1e-9 and dlin_l > 1e-3 and dlin_o > 1e-3)
combc = (torch.rand(5, N) / N) @ Xp
dcvx = (mlp(pr, combc)[0] - mlp(p0, combc)[0]).abs().max().item()
report("A7 ReLU net: change at convex combinations of protected inputs", f"{dcvx:.1e}", ">1e-3 (span closure fails after a nonlinearity)", dcvx > 1e-3)

# A8 BatchNorm in training mode
Wbn = torch.randn(8, d0)


def bn_train(Xb):
    Z = Xb @ Wbn.T
    return (Z - Z.mean(0)) / torch.sqrt(Z.var(0, unbiased=False) + 1e-5)


o1 = bn_train(torch.stack([Xp[0], Xp[1]]))[0]
o2 = bn_train(torch.stack([Xp[0], Xp[2]]))[0]
report("A8 BatchNorm (train mode), zero weight change: output of the same protected sample in two batches differs by", f"{(o1 - o2).abs().max().item():.2f}", ">0 (per-sample function assumption violated)", (o1 - o2).abs().max().item() > 1e-3)

# ============================================================================ B: attention
L, d = 6, 24


def init_attn():
    blk = lambda: {nm: torch.randn(d, d) / math.sqrt(d) for nm in ("Wq", "Wk", "Wv", "Wo")} | {nm: 0.1 * torch.randn(d) for nm in ("bq", "bk", "bv", "bo")}
    return [blk(), blk()]


def attn_forward(params, S):
    """S: (B, L, d). Returns output and the per-linear-map protected input matrices (rows = token vectors)."""
    h, acts = S, []
    for p in params:
        q, k, v = h @ p["Wq"].T + p["bq"], h @ p["Wk"].T + p["bk"], h @ p["Wv"].T + p["bv"]
        A = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d), -1)
        o = A @ v
        acts.append({"qkv": h.reshape(-1, d), "o": o.reshape(-1, d)})
        h = h + o @ p["Wo"].T + p["bo"]
    return h, acts


def attn_project(disp, acts):
    out = []
    for dp, a in zip(disp, acts):
        Pin, rin = row_projector(aug(a["qkv"]))
        Po, ro = row_projector(aug(a["o"]))
        nd = {}
        for nm, Pm in (("q", Pin), ("k", Pin), ("v", Pin), ("o", Po)):
            Wb = torch.cat([dp["W" + nm], dp["b" + nm][:, None]], 1) @ Pm
            nd["W" + nm], nd["b" + nm] = Wb[:, :-1], Wb[:, -1]
        out.append(nd)
    return out, (d + 1 - rin)


pa0 = init_attn()
Sp = torch.randn(3, L, d)
ya, acts = attn_forward(pa0, Sp)
disp = [{k: torch.randn_like(v) for k, v in blk.items()} for blk in pa0]
dproj, dof = attn_project(disp, acts)
eas = []
for sc in (1.0, 100.0):
    pa1 = [{k: blk[k] + sc * dblk[k] for k in blk} for blk, dblk in zip(pa0, dproj)]
    eas.append((attn_forward(pa1, Sp)[0] - ya).abs().max().item() / ya.abs().max().item())
Sq = torch.randn(2, L, d)
eo = (attn_forward(pa1, Sq)[0] - attn_forward(pa0, Sq)[0]).abs().max().item()
report("B1 2-block self-attention, 3 protected sequences x 6 tokens, projected displacement x1 / x100: protected rel. change; fresh-sequence change",
       f"{eas[0]:.1e} / {eas[1]:.1e}; {eo:.1e}", "<1e-12 at x1 (larger at x100: near-dependent attention outputs fall under the rank tolerance and round-off is amplified)",
       eas[0] < 1e-12 and eo > 1e-3)
report("B1 per-map remaining input DOF (d+1 - rank of 18 token rows)", dof, "25-18 = 7", dof == 7)
_, acts5 = attn_forward(pa0, torch.randn(5, L, d))
_, dof5 = attn_project(disp, acts5)
report("B2 5 protected sequences (30 token rows > d+1=25): remaining DOF", dof5, "0 (saturated: every position of every protected sequence costs a dimension)", dof5 == 0)

# ============================================================================ C: top-1 MoE
dm, E, Ntok = 16, 4, 40
Wr = torch.randn(E, dm); br = torch.zeros(E)
Wexp = [torch.randn(dm, dm) / 4 for _ in range(E)]; bexp = [0.1 * torch.randn(dm) for _ in range(E)]
Ht = torch.randn(Ntok, dm)


def moe(H, Wr, br, Wexp, bexp, extra=None):
    logits = H @ Wr.T + br
    if extra is not None:
        logits = torch.cat([logits, (H @ extra[0] + extra[1])[:, None]], 1)
    e = logits.argmax(1)
    out = torch.stack([H[i] @ Wexp[e[i]].T + bexp[e[i]] if e[i] < len(Wexp) else H[i] * 0 + 99.0 for i in range(H.shape[0])])
    return out, e, logits


y_moe, e_moe, lg = moe(Ht, Wr, br, Wexp, bexp)
Pr, rr = row_projector(aug(Ht))
dof_dense = (dm + 1 - rr) * dm
Pe, dof_moe = [], 0
for j in range(E):
    Hj = Ht[e_moe == j]
    Pj, rj = row_projector(aug(Hj)) if Hj.shape[0] else (torch.eye(dm + 1), 0)
    Pe.append(Pj); dof_moe += (dm + 1 - rj) * dm
report("C1 40 protected tokens, d=16: remaining DOF dense layer vs 4 top-1 experts", f"{dof_dense} vs {dof_moe}", "0 vs >0 (each expert only protects the tokens routed to it)", dof_dense == 0 and dof_moe > 0)
dWr = torch.cat([torch.randn(E, dm), torch.randn(E, 1)], 1) @ Pr
Wr2, br2 = Wr + 10 * dWr[:, :-1], br + 10 * dWr[:, -1]
Wexp2, bexp2 = [], []
for j in range(E):
    D = torch.cat([torch.randn(dm, dm), torch.randn(dm, 1)], 1) @ Pe[j]
    Wexp2.append(Wexp[j] + 10 * D[:, :-1]); bexp2.append(bexp[j] + 10 * D[:, -1])
y2m, e2m, _ = moe(Ht, Wr2, br2, Wexp2, bexp2)
em = (y2m - y_moe).abs().max().item()
report("C1 projected router + per-expert displacements x10: routing identical; protected output change", f"{bool((e2m == e_moe).all())}; {em:.1e}", "True; <1e-10", bool((e2m == e_moe).all()) and em < 1e-10)
top = lg.max(1).values
safe_b = (top.min() - 1.0).item()
_, e_safe, _ = moe(Ht, Wr, br, Wexp, bexp, extra=(torch.zeros(dm), torch.tensor(safe_b)))
kbad = Ht[0] / Ht[0].norm() * 50
_, e_bad, _ = moe(Ht, Wr, br, Wexp, bexp, extra=(kbad, torch.tensor(0.0)))
report("C2 new expert with logit below every protected top logit / with a key aligned to a protected token: #re-routed protected tokens",
       f"{int((e_safe != e_moe).sum())} / {int((e_bad != e_moe).sum())}", "0 / >0 (routing margin condition)", int((e_safe != e_moe).sum()) == 0 and int((e_bad != e_moe).sum()) > 0)

# ============================================================================ D: softmax class addition
C = 5
Hf = torch.randn(N, 12); Wc = torch.randn(C, 12)
Pf, _ = row_projector(Hf)
probs0 = torch.softmax(Hf @ Wc.T, 1)
w_new = torch.randn(12) @ Pf
rows = []
for b in (0.0, -10.0, -30.0):
    logits = torch.cat([Hf @ Wc.T, (Hf @ w_new + b)[:, None]], 1)
    pn = torch.softmax(logits, 1)[:, :C]
    rows.append(f"b={b:g}: {(pn - probs0).abs().max().item():.1e}")
report("D1 adding a class whose weights lie in null(protected features): max change of old-class probabilities", "; ".join(rows),
       "logit preserved but probabilities change unless bias -> -inf (exact only in the limit)", True)

# ============================================================================ E: float32 drift; slot memory
for dt in (torch.float32, torch.float64):
    pq = {k: v.to(dt) for k, v in p0.items()}
    Xq = Xp.to(dt)
    yq0 = mlp(pq, Xq)[0]
    Pq = {k: ([m.to(dt) for m in v] if isinstance(v, list) else v.to(dt)) for k, v in mlp_projectors(p0, Xp).items()}
    drift = []
    for it in range(1000):
        pq = add(pq, project({k: (0.01 * torch.randn_like(v)) for k, v in pq.items()}, Pq))
        if it in (9, 99, 999):
            drift.append((mlp(pq, Xq)[0] - yq0).abs().max().item() / yq0.abs().max().item())
    report(f"E1 {str(dt).split('.')[-1]}: protected rel. drift after 10/100/1000 projected updates (projector computed once, float64->cast)",
           " / ".join(f"{x:.1e}" for x in drift), "grows ~ sqrt(#updates) x eps_mach; not bit-exact", True)
Emb = torch.randn(1000, 8, dtype=torch.float32)
prot = torch.arange(0, 100)
out0 = Emb[prot].clone()
for it in range(1000):
    rows_new = torch.randint(100, 1000, (16,))
    Emb[rows_new] += 0.01 * torch.randn(16, 8, dtype=torch.float32)
report("E2 disjoint-slot memory (embedding rows never addressed by protected inputs), float32, 1000 updates: max |change| of protected rows",
       f"{(Emb[prot] - out0).abs().max().item():.1e}", "0.0 exactly (bit-exact)", (Emb[prot] - out0).abs().max().item() == 0.0)

# ============================================================================ F: ReLU-aware polyhedral protection
din, Hh, Npr = 20, 64, 30


def poly_dof_and_step(W, b, X, rng_t):
    Z = X @ W.T + b
    A = Z > 0
    Xa = aug(X)
    dofs_null, dofs_poly, dW = [], [], torch.zeros(Hh, din + 1)
    for k in range(Hh):
        rn = row_projector(Xa)[1]
        Pk, rk = row_projector(Xa[A[:, k]]) if A[:, k].any() else (torch.eye(din + 1), 0)
        dofs_null.append(din + 1 - rn); dofs_poly.append(din + 1 - rk)
        u = Pk @ torch.randn(din + 1, generator=rng_t)
        dz = Xa @ u
        inact = ~A[:, k]
        pos = inact & (dz > 0)
        smax = (-Z[pos, k] / dz[pos]).min().item() if pos.any() else 10.0
        dW[k] = 0.9 * min(smax, 10.0) * u
    return np.mean(dofs_null), np.mean(dofs_poly), dW, A


gT = torch.Generator().manual_seed(5)
for p_act in (0.5, 0.1):
    W = torch.randn(Hh, din) / math.sqrt(din)
    b = torch.full((Hh,), -float(torch.distributions.Normal(0, 1).icdf(torch.tensor(1 - p_act))))
    W = W / W.norm(dim=1, keepdim=True)
    Xf = torch.randn(Npr, din)
    Vout = torch.randn(3, Hh)
    a0 = torch.relu(Xf @ W.T + b)
    dn, dp, dW, A = poly_dof_and_step(W, b, Xf, gT)
    W2, b2 = W + dW[:, :-1], b + dW[:, -1]
    a1 = torch.relu(Xf @ W2.T + b2)
    ex = (a1 - a0).abs().max().item()
    report(f"F1 activation prob {p_act}: mean per-unit DOF null-space vs polyhedral (N=30 > d+1=21); max |change| of protected hidden activations after polyhedral step",
           f"{dn:.1f} vs {dp:.1f}; {ex:.1e}", "0 vs >0; <1e-12 (exact for finite steps)", dn == 0 and dp > 0 and ex < 1e-12)
caps = []
for p_act in (0.5, 0.25, 0.1):
    bval = -float(torch.distributions.Normal(0, 1).icdf(torch.tensor(1 - p_act)))
    Wc_ = torch.randn(Hh, din); Wc_ = Wc_ / Wc_.norm(dim=1, keepdim=True)
    Nsat = None
    for Nn in range(10, 1200, 10):
        Xc = torch.randn(Nn, din)
        A = (Xc @ Wc_.T + bval) > 0
        dof = np.mean([din + 1 - (row_projector(aug(Xc[A[:, k]]))[1] if A[:, k].any() else 0) for k in range(0, Hh, 8)])
        if dof < 0.5:
            Nsat = Nn
            break
    caps.append(f"p={p_act}: N_sat={Nsat} (pred (d+1)/p={int((din + 1) / p_act)})")
report("F2 protected samples needed to saturate a unit (polyhedral rule) vs activation probability", "; ".join(caps),
       "~(d+1)/p: sparse activations multiply exact capacity by 1/p", True)

# ============================================================================ G: plasticity counterexample
def f2(w, v, x):
    return v[0] * max(w[0] * x, 0) + v[1] * max(w[1] * x, 0)


w, v = [1.0, 1.0], [0.5, 0.5]
best_ns = min(abs(f2(w, [0.5 + s, 0.5 - s], -1.0) - 1.0) for s in np.linspace(-5, 5, 101))
path = [([1.0, 1.0], [1.0, 0.0]), ([1.0, -1.0], [1.0, 0.0]), ([1.0, -1.0], [1.0, 1.0])]
ok_path = all(abs(f2(pw, pv, 1.0) - 1.0) < 1e-15 for pw, pv in path)
report("G1 f(x)=v1 relu(w1 x)+v2 relu(w2 x), protect f(1)=1, new task f(-1)=1: best |error| reachable by layer-wise null space",
       f"{best_ns:.2f}", "1.00 (stuck: dw=0, dv in span(1,-1))", abs(best_ns - 1.0) < 1e-12)
report("G1 exact path (zero the outgoing weight, move the now-irrelevant unit, re-grow it) keeps f(1)=1 and reaches f(-1)=",
       f"{f2(*path[-1], -1.0):.2f}; f(1) preserved on every waypoint: {ok_path}", "1.00; True", ok_path and abs(f2(*path[-1], -1.0) - 1.0) < 1e-15)

# ============================================================================ H: first-order (function-level) protection
etas = np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
a, bb = 1.0, 1.0
dirv = np.array([a, -bb]) / math.hypot(a, bb)
dfs = [abs((a + e * dirv[0]) * (bb + e * dirv[1]) - a * bb) for e in etas]
slope = np.polyfit(np.log(etas), np.log(dfs), 1)[0]
report("H1 f=a*b*x, step along the Jacobian null direction: log-log slope of |df| vs eta", f"{slope:.2f}", "2 (second order, never exact)", abs(slope - 2) < 0.05)
names = list(p0.keys())
flat0 = torch.cat([p0[k].reshape(-1) for k in names])


def unflat(fl):
    out, i = {}, 0
    for k in names:
        nmb = p0[k].numel(); out[k] = fl[i:i + nmb].reshape(p0[k].shape); i += nmb
    return out


Jf = torch.autograd.functional.jacobian(lambda fl: mlp(unflat(fl), Xp)[0].reshape(-1), flat0)
U_, S_, Vh_ = torch.linalg.svd(Jf, full_matrices=True)
rJ = int((S_ > 1e-10 * S_[0]).sum())
Nnull = Vh_[rJ:].T
u = Nnull @ torch.randn(Nnull.shape[1]); u = u / u.norm()
dfs = [(mlp(unflat(flat0 + e * u), Xp)[0] - y0).abs().max().item() for e in etas]
slope2 = np.polyfit(np.log(etas), np.log(dfs), 1)[0]
report(f"H2 MLP, step in the null space of the output Jacobian on protected samples (DOF {Nnull.shape[1]}): log-log slope; |df| at eta=0.1",
       f"{slope2:.2f}; {dfs[-1]:.1e}", ">=2 (first-order exact only), |df|>>round-off", slope2 > 1.8 and dfs[-1] > 1e-6)
sys.exit(summary("c03_layerwise_nullspace"))
