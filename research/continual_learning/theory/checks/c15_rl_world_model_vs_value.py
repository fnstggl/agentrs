"""Checks for Section 8 (RL):
 T8.1  shared dynamics, task-specific rewards: count/one-hot-ridge world model learned sequentially over
       tasks == pooled joint fit (exact), and planning with it solves every past task (no forgetting);
 P8.2  a single unconditioned Q cannot be optimal for two tasks: min_Q max_k ||Q - Q*_k||_inf
       == 1/2 ||Q*_1 - Q*_2||_inf > 0;
 P8.3  misspecified (global linear) world model: adding task-2 data degrades task-1-visitation accuracy
       (dilution); local (partition) features: unchanged;
 P8.4  bootstrapping: perturbing values on S2 changes the fixed point on S1 by at most
       gamma p/(1-gamma+gamma p) * ||delta||  (p = max prob. of reaching S2 in one step), attained up to slack;
 P8.5  linear TD fixed point: realisable => independent of data distribution D; non-realisable => depends on D;
 P1.8b/c forgetting with zero parameter change (frozen sub-policy, stale value estimate)."""
import numpy as np
from common import check, info, finish, rng

R = rng(15)
S, A, K, g = 12, 3, 4, 0.9
Ptrue = R.dirichlet(np.ones(S) * 0.3, size=(S, A))           # P[s,a,s']
rewards = [R.normal(size=(S, A)) for _ in range(K)]


def vi(P, r, iters=2000):
    Q = np.zeros((S, A))
    for _ in range(iters):
        Q = r + g * P @ Q.max(1)
    return Q


def policy_return(P, r, pi):          # exact evaluation of deterministic policy pi[s]
    Ppi = P[np.arange(S), pi]; rpi = r[np.arange(S), pi]
    return np.linalg.solve(np.eye(S) - g * Ppi, rpi)


Qstar = [vi(Ptrue, r) for r in rewards]
counts_seq = np.zeros((S, A, S)); data = []
for kk in range(K):                              # task k data: eps-greedy wrt Q*_k from random starts
    D = []
    for ep in range(150):
        s = R.integers(S)
        for t in range(30):
            a = Qstar[kk][s].argmax() if R.random() > 0.2 else R.integers(A)
            s2 = R.choice(S, p=Ptrue[s, a]); D.append((s, a, s2)); s = s2
    for (s, a, s2) in D:
        counts_seq[s, a, s2] += 1                # incremental sufficient statistics
    data.append(D)
counts_joint = np.zeros((S, A, S))
for D in data:
    for (s, a, s2) in D:
        counts_joint[s, a, s2] += 1
check("T8.1a", "sequential count/one-hot-ridge world model == pooled joint fit", float(np.abs(counts_seq - counts_joint).max()),
      "== 0", np.abs(counts_seq - counts_joint).max() == 0)
Phat = (counts_seq + 1e-3) / (counts_seq + 1e-3).sum(2, keepdims=True)
gaps = []
for kk in range(K):
    pi = vi(Phat, rewards[kk]).argmax(1)
    v_pl = policy_return(Ptrue, rewards[kk], pi); v_opt = policy_return(Ptrue, rewards[kk], Qstar[kk].argmax(1))
    gaps.append((v_opt - v_pl).mean() / np.abs(v_opt).mean())
info(f"planning with the cumulative model: relative value gap per past task {[f'{x:.3f}' for x in gaps]}")
check("T8.1b", "planning on the cumulatively learned model solves every past task (relative gap)", float(max(gaps)), "< 0.05",
      max(gaps) < 0.05)

d12 = np.abs(Qstar[0] - Qstar[1]).max()
Qmid = (Qstar[0] + Qstar[1]) / 2
check("P8.2", "best shared unconditioned Q: max_k ||Q-Q*_k|| = 1/2||Q*_1-Q*_2|| (> 0)", f"{np.abs(Qmid-Qstar[0]).max():.4f} vs {d12/2:.4f}",
      "equal and > 0", abs(np.abs(Qmid - Qstar[0]).max() - d12 / 2) < 1e-12 and d12 > 0)

# P8.3 dilution with a misspecified global linear model vs local one-hot features
Sx = 60
xs = np.linspace(-3, 3, Sx); trans = np.sin(1.5 * xs)          # deterministic 1-D mechanism s' = sin(1.5 s)
feat_g = lambda x: np.stack([np.ones_like(x), x, x ** 2], 1)   # global features (misspecified)
feat_l = lambda x: (np.abs(x[:, None] - xs[None, :]) < 1e-9).astype(float)  # local (tabular) features
reg1 = xs < 0; reg2 = xs >= 0                                   # task 1 visits s<0, task 2 visits s>=0
def fit(F, w):
    return np.linalg.solve(1e-6 * np.eye(F.shape[1]) + (F * w[:, None]).T @ F, (F * w[:, None]).T @ trans)
out = {}
for name, fe in [("global", feat_g), ("local", feat_l)]:
    F = fe(xs)
    w1 = fit(F, reg1.astype(float)); w12 = fit(F, reg1 + 5.0 * reg2)   # after task 2 (more data in region 2)
    e1 = np.mean((F[reg1] @ w1 - trans[reg1]) ** 2); e12 = np.mean((F[reg1] @ w12 - trans[reg1]) ** 2)
    out[name] = (e1, e12)
info(f"task-1-region model error before/after task-2 data: global {out['global'][0]:.4f}->{out['global'][1]:.4f}, "
     f"local {out['local'][0]:.2e}->{out['local'][1]:.2e}")
check("P8.3", "misspecified global model: task-1 error grows with task-2 data; local features: unchanged",
      f"global x{out['global'][1]/out['global'][0]:.1f}; local diff {abs(out['local'][1]-out['local'][0]):.1e}",
      "global grows >2x, local diff < 1e-10", out["global"][1] > 2 * out["global"][0] and abs(out["local"][1] - out["local"][0]) < 1e-10)

# P8.4 bootstrapping propagation bound
pi = Qstar[0].argmax(1); Ppi = Ptrue[np.arange(S), pi]; rpi = rewards[0][np.arange(S), pi]
S1, S2 = np.arange(0, 8), np.arange(8, S)
P11, P12 = Ppi[np.ix_(S1, S1)], Ppi[np.ix_(S1, S2)]
worst = 0.0
for _ in range(2000):
    dl = R.normal(size=len(S2)); dl /= np.abs(dl).max()
    dV1 = np.linalg.solve(np.eye(len(S1)) - g * P11, g * P12 @ dl)
    worst = max(worst, np.abs(dV1).max())
pmax = P12.sum(1).max()
bound = g * pmax / (1 - g + g * pmax)
dV1_ones = np.linalg.solve(np.eye(len(S1)) - g * P11, g * P12 @ np.ones(len(S2)))
check("P8.4", "bootstrap propagation |dV_S1| <= gamma p/(1-gamma+gamma p) |dV_S2| (<= gamma)",
      f"worst={max(worst, np.abs(dV1_ones).max()):.4f}, bound={bound:.4f}", "worst <= bound", max(worst, np.abs(dV1_ones).max()) <= bound + 1e-12)

# P8.5 linear TD fixed point and the data distribution
Vpi = policy_return(Ptrue, rewards[0], pi)
Phi_real = np.column_stack([Vpi, R.normal(size=(S, 3))])        # V^pi in span(Phi): realisable
Phi_mis = R.normal(size=(S, 4))                                 # not realisable
def td_fp(Phi, dvec):
    Dm = np.diag(dvec)
    return Phi @ np.linalg.solve(Phi.T @ Dm @ (Phi - g * Ppi @ Phi), Phi.T @ Dm @ rpi)
d_a, d_b = R.dirichlet(np.ones(S)), R.dirichlet(np.ones(S) * 0.2)
real_diff = np.abs(td_fp(Phi_real, d_a) - td_fp(Phi_real, d_b)).max()
mis_diff = np.abs(td_fp(Phi_mis, d_a) - td_fp(Phi_mis, d_b)).max()
check("P8.5", "linear TD fixed point: realisable -> D-invariant (== V^pi); misspecified -> depends on D",
      f"realisable diff={real_diff:.1e} (err vs V^pi {np.abs(td_fp(Phi_real,d_a)-Vpi).max():.1e}), misspecified diff={mis_diff:.2f}",
      "realisable < 1e-9, misspecified > 1e-2", real_diff < 1e-9 and mis_diff > 1e-2)

# P1.8b/c forgetting with zero parameter change
SA = np.arange(0, 6); SB = np.arange(6, S)
pi_old = Qstar[0].argmax(1).copy()                 # policy trained for task 0
pi_new = pi_old.copy(); pi_new[SB] = Qstar[1].argmax(1)[SB]   # module B re-trained for task 1; module A frozen
frozen_same = np.array_equal(pi_old[SA], pi_new[SA])
V_old, V_new = policy_return(Ptrue, rewards[0], pi_old), policy_return(Ptrue, rewards[0], pi_new)
dA = np.abs(V_old[SA] - V_new[SA]).max()
check("P1.8b", "frozen sub-policy on S_A (bitwise same) but changed module on S_B: task-0 return from S_A states changes",
      f"frozen identical={frozen_same}, max return change on S_A={dA:.3f}", "identical and change > 1e-3", frozen_same and dA > 1e-3)
V_theta = V_old.copy()                             # value estimate, exact for the old policy, parameters never touched
stale = np.abs(V_theta - V_new).max()
check("P1.8c", "value estimate with unchanged parameters becomes wrong for the changed policy", float(stale), "> 1e-3", stale > 1e-3)
finish()
