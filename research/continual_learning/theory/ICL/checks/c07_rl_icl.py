"""C07 - ICL and reinforcement learning (ICL_EXTENSIONS Q8).

  (a) [THM-ours Q8.3] Bootstrapped value targets violate the shared-model assumption across iterations: ICL over
      fitted-Q/value iterations freezes the first (wrong) target. One-state MDP, r=1, gamma=0.9, V*=10.
  (b) [THM-ours Q8.1] Stationary dynamics satisfy it: a linear world model s' = A s + B a learned by ICL (CLR on the
      shared input phi=[s;a]) across tasks with different visitation subspaces identifies the dynamics on the union of
      visited directions, keeps every past transition exactly, and leaves exactly the unvisited directions free (the
      ICL null space = the epistemically unidentified subspace). Sequential gradient fine-tuning forgets.
  (c) [THM-ours Q8.2] Task-agnostic values under different rewards: no common minimiser; ICL keeps task 1 and incurs
      regret on task 2; conditioning the value on a task code restores a common minimiser.
"""
import sys
import numpy as np
from _common import report, summary, null_basis, pinv_abs

rng = np.random.default_rng(17)


def icl_step(w, K, X, y, tol=1e-9):
    """Matrix-valued CLR: W (d_in x d_out), shared K (d_in x k); all output columns share the input null space."""
    if K.shape[1] == 0:
        return w, K
    abs_tol = tol * max(X.shape) * np.linalg.norm(X, 2)
    Xb = X @ K
    return w + K @ (pinv_abs(Xb, abs_tol) @ (y - X @ w)), K @ null_basis(Xb, abs_tol=abs_tol)


# (a) fitted value iteration with ICL constraints
gamma, r = 0.9, 1.0
V_icl, K = np.zeros((1, 1)), np.eye(1)
V_fqi = 0.0
X = np.ones((1, 1))
for k in range(50):
    V_icl_new, K = icl_step(V_icl, K, X, np.array([[r + gamma * V_icl[0, 0]]]))
    V_icl = V_icl_new
    V_fqi = r + gamma * V_fqi
report("C07a one-state MDP, 50 value iterations: ICL-constrained value vs plain iteration vs V*", f"{V_icl[0, 0]:.3f} vs {V_fqi:.3f} vs 10",
       "ICL stuck at the first target 1.0", abs(V_icl[0, 0] - 1.0) < 1e-12 and abs(V_fqi - 10) < 0.1)

# (b) linear world model
ds, da = 6, 2
A = rng.standard_normal((ds, ds)) * 0.4; B = rng.standard_normal((ds, da))
base = np.linalg.qr(rng.standard_normal((ds, ds)))[0]
dirs = base.copy()
dirs[:, :4] = base[:, :4] @ (np.eye(4) + 0.8 * rng.standard_normal((4, 4)))   # visited slices: non-orthogonal
dirs[:, :4] /= np.linalg.norm(dirs[:, :4], axis=0)
tasks = []
for t in range(4):                                    # task t visits a 1-dim slice of state space (+ all actions)
    S = np.outer(rng.standard_normal(30), dirs[:, t])
    Aa = rng.standard_normal((30, da))
    Phi = np.hstack([S, Aa])
    tasks.append((Phi, Phi @ np.vstack([A.T, B.T])))
Wt = np.vstack([A.T, B.T])                            # (ds+da) x ds
W, K = np.zeros((ds + da, ds)), np.eye(ds + da)
W_sgd = np.zeros((ds + da, ds))
for Phi, Y in tasks:
    W, K = icl_step(W, K, Phi, Y)
    for it in range(3000):
        W_sgd -= 0.01 * Phi.T @ (Phi @ W_sgd - Y) / Phi.shape[0]
err_icl = max(np.abs(Phi @ W - Y).max() for Phi, Y in tasks)
err_sgd = max(np.abs(Phi @ W_sgd - Y).max() for Phi, Y in tasks[:-1])
union_rank = np.linalg.matrix_rank(np.vstack([Phi for Phi, _ in tasks]))
report("C07b world-model ICL over 4 tasks with different visited state slices: max error on ALL past transitions", f"{err_icl:.1e}", "<1e-10", err_icl < 1e-10)
report("C07b sequential gradient fine-tuning (to convergence on each task): max error on earlier tasks' transitions", f"{err_sgd:.2f}",
       ">0.05 (forgets when visited slices are non-orthogonal)", err_sgd > 0.05)
unv = base[:, 4:]
s_unv = np.hstack([unv @ rng.standard_normal(2), np.zeros(da)])
s_vis = np.hstack([dirs[:, :4] @ rng.standard_normal(4), rng.standard_normal(da)])
report("C07b dim of ICL null space vs unvisited input directions; error on a fresh visited-span / unvisited input",
       f"{K.shape[1]} vs {ds + da - union_rank}; {np.abs(s_vis @ (W - Wt)).max():.1e} / {np.abs(s_unv @ (W - Wt)).max():.2f}",
       "equal; ~0 / >0 (null space = epistemic uncertainty)", K.shape[1] == ds + da - union_rank and np.abs(s_vis @ (W - Wt)).max() < 1e-9 and np.abs(s_unv @ (W - Wt)).max() > 1e-3)

# (c) values under two reward functions on the same 3 states (task-agnostic tabular regression on Q targets)
Q1 = np.array([1.0, 2.0, 3.0]); Q2 = np.array([3.0, 0.0, 1.0])
Xs = np.eye(3)
w, K = np.zeros(3), np.eye(3)
w, K = icl_step(w[:, None], K, Xs, Q1[:, None])
w2, K2 = icl_step(w, K, Xs, Q2[:, None])
report("C07c task-agnostic Q-regression, rewards differ: regret on task 2 after ICL", f"{np.sum((w2[:, 0] - Q2) ** 2):.1f}", ">0, task-1 values kept", np.sum((w2[:, 0] - Q2) ** 2) > 1 and np.allclose(w2[:, 0], Q1))
Xc1 = np.hstack([np.eye(3), np.eye(3), np.zeros((3, 3))]); Xc2 = np.hstack([np.eye(3), np.zeros((3, 3)), np.eye(3)])
w, K = np.zeros((9, 1)), np.eye(9)
w, K = icl_step(w, K, Xc1, Q1[:, None]); w, K = icl_step(w, K, Xc2, Q2[:, None])
report("C07c task-conditioned features [s, s*1{task1}, s*1{task2}]: both tasks exact", f"{np.abs(Xc1 @ w[:, 0] - Q1).max():.1e}, {np.abs(Xc2 @ w[:, 0] - Q2).max():.1e}", "~0, ~0",
       np.abs(Xc1 @ w[:, 0] - Q1).max() < 1e-10 and np.abs(Xc2 @ w[:, 0] - Q2).max() < 1e-10)
sys.exit(summary("c07_rl_icl"))
