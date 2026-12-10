"""Team K critic: numerical checks of RD THEORY claims (counterexamples / corrections). Pure numpy, < 5 s.
Run: python theory_checks.py  (from anywhere; imports RD's rdlib read-only)."""
import itertools, sys
import numpy as np
sys.path.insert(0, "/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/RD")
from rdlib import Stats, solve

def state(z, y, ncls=2):
    st = Stats(1, ncls); st.add(np.asarray(z, float)[:, None], np.asarray(y)); return st

# ---- K-T1  RD-1(a) 'only if' needs real weights / real targets. Unit-weight one-hot histories on
#      M = {0, 1, sqrt2}, tau = (1, z): (S,B,n) is injective, so EVERY phi' (here z^2, nonlinear on M) is transportable.
def fiber_check(support, cap=3, phi=lambda z: z ** 2):
    seen, clash = {}, 0
    for counts in itertools.product(range(cap + 1), repeat=2 * len(support)):
        z, y = [], []
        for c in range(2):
            for k, v in enumerate(support):
                z += [v] * counts[c * len(support) + k]; y += [c] * counts[c * len(support) + k]
        if not z: continue
        st = state(z, y)
        key = tuple(np.round(np.concatenate([st.S.ravel(), st.B.ravel()]), 9))
        val = tuple(np.round([sum(phi(zz) for zz, yy in zip(z, y) if yy == c) for c in range(2)], 9))
        if key in seen and seen[key] != val: clash += 1
        seen.setdefault(key, val)
    return clash
print("K-T1 RD-1(a) unit-weight: support {0,1,2} clashes:", fiber_check([0.0, 1.0, 2.0]),
      "| support {0,1,sqrt2} clashes:", fiber_check([0.0, 1.0, np.sqrt(2.0)]),
      "(0 => (S,B,n) determines sum phi' y^T although phi'=z^2 is not linear in tau on M)")

# ---- K-T2  RD-1.1 as worded ('g not affine on span tau(M) => no exact transport') is false:
#      tau(M) = {(1,0),(1,1)} (binary z), g(z) = z^3 invertible and non-affine on R, yet g = z on the support.
rng = np.random.default_rng(0)
z = rng.integers(0, 2, 50).astype(float); y = rng.integers(0, 2, 50)
st = state(z, y); stg = state(z ** 3, y)
print("K-T2 RD-1.1 counterexample: lin transport with T=id exact for g=z^3 on binary support:",
      np.allclose(st.S, stg.S) and np.allclose(st.B, stg.B))

# ---- K-T3  RD-2(b): ridge over z = M psi (M: k x D, rank k) == generalised ridge over psi on row(M) with precision
#      lam*(M^T M)^+ , NOT lam*(M M^T)^{-1} (k x k; ill-typed; wrong even in an orthonormal row-space basis).
D, k, n, lam = 6, 3, 40, 2.0
Psi = rng.normal(size=(n, D)); Y = rng.normal(size=(n, 2)); M = rng.normal(size=(k, D))
Z = Psi @ M.T
wz = np.linalg.solve(Z.T @ Z + lam * np.eye(k), Z.T @ Y); w_true = M.T @ wz
Q = np.linalg.qr(M.T)[0]                       # D x k orthonormal basis of row(M)
def gen_ridge(P):                              # w = Q c, penalty lam * c^T P c
    A = Q.T @ Psi.T @ Psi @ Q + lam * P
    return Q @ np.linalg.solve(A, Q.T @ Psi.T @ Y)
P_ok = Q.T @ np.linalg.pinv(M.T @ M) @ Q
P_lit = np.linalg.inv(M @ M.T)                 # the literal RD-2(b) formula read in Q-coordinates
print("K-T3 RD-2(b): (M^T M)^+ matches:", np.allclose(gen_ridge(P_ok), w_true),
      "| (M M^T)^-1 matches:", np.allclose(gen_ridge(P_lit), w_true),
      "max|diff| literal:", float(np.abs(gen_ridge(P_lit) - w_true).max()))

# ---- K-T4  RD-4(c) 'under any prior symmetric under same-tau label swaps, E[sum e y^T | state] = 0' is false.
#      Old inputs z = 0,1,1,2 with g = z^2; T = least squares of g on (1,z) over the OLD data (best case: sum e tau^T=0).
zo = np.array([0., 1., 1., 2.]); g = zo ** 2
X = np.c_[np.ones(4), zo]; T = np.linalg.lstsq(X, g, rcond=None)[0]; e = g - X @ T
# Prior = point mass on labelling A={z=1,z=1}, B={0,2} (+ all same-tau swaps, which are trivial here) -> symmetric.
yA = np.array([0, 1, 1, 0])
print("K-T4 RD-4(c): residuals e =", e.round(3), "sum e tau^T =", (X.T @ e).round(12),
      "| E[sum_{class A} e | state] =", float(e[yA == 1].sum()), "(!= 0)")
# Uniform prior over ALL histories consistent with the state (also kernel swaps): labelling A={0,2} is consistent too.
yA2 = np.array([1, 0, 0, 1])
same = np.allclose(state(zo, yA).B, state(zo, yA2).B)
print("     uniform-over-fibre posterior mean of sum_A e:", float((e[yA == 1].sum() + e[yA2 == 1].sum()) / 2),
      "(=0 only because this fibre is symmetric); fibre has 2 members:", same)
# With T fitted on CURRENT data (as in rdlib), even the bias block is off: current z ~ {2,3}
zc = np.array([2., 3., 3., 2.]); Tc = np.linalg.lstsq(np.c_[np.ones(4), zc], zc ** 2, rcond=None)[0]; ec = g - X @ Tc
print("     T fitted on current data: sum_old e =", float(ec.sum()), "sum_A e =", float(ec[yA == 1].sum()))

# ---- K-T5  RD-5 prior transport: true, but NOT implemented in rdlib and NOT tested (test uses lam=1e-9).
Zold = rng.normal(size=(300, 5)); yold = rng.integers(0, 4, 300); Zc = rng.normal(size=(60, 5))
Mm, b = rng.normal(size=(5, 5)), rng.normal(size=5); f = lambda Zz: Zz @ Mm + b
st0 = Stats(5, 4); st0.add(Zold, yold)
st1 = st0.copy(); st1.transport(Zc, f(Zc), noise=False, eps=0.0)
lam = 30.0
P = np.eye(6); P[0, 0] = 1e-8
W0 = solve(st0, lam, range(4))
W1 = solve(st1, lam, range(4))                                       # rdlib: prior lam*P re-imposed
A = np.zeros((6, 6)); A[0, 0] = 1; A[:, 1:] = np.linalg.solve(np.c_[np.ones(60), Zc].T @ np.c_[np.ones(60), Zc], np.c_[np.ones(60), Zc].T @ f(Zc))
W2 = np.linalg.solve(st1.S + lam * A.T @ P @ A, st1.B)                # RD-5: Lambda' = A^T Lambda A
p0 = np.c_[np.ones(300), Zold] @ W0
print("K-T5 RD-5 lam=30: max pred diff, rdlib re-imposed prior:", float(np.abs(np.c_[np.ones(300), f(Zold)] @ W1 - p0).max()),
      "| transported prior:", float(np.abs(np.c_[np.ones(300), f(Zold)] @ W2 - p0).max()))

# ---- K-T6  RD-4(d) bound sanity (random instance)
Sh = st0.S + rng.normal(scale=5, size=st0.S.shape); Sh = (Sh + Sh.T) / 2 + 50 * np.eye(6); Bh = st0.B + rng.normal(size=st0.B.shape)
Lm = lam * P; A_ = st0.S + Lm; Ah = Sh + Lm; W = np.linalg.solve(A_, st0.B); Wh = np.linalg.solve(Ah, Bh)
lhs = np.linalg.norm(W - Wh, 2); rhs = np.linalg.norm(np.linalg.inv(Ah), 2) * (np.linalg.norm(st0.B - Bh, 2) + np.linalg.norm(st0.S - Sh, 2) * np.linalg.norm(W, 2))
print("K-T6 RD-4(d) bound holds:", lhs <= rhs + 1e-12, round(float(lhs), 4), "<=", round(float(rhs), 4))
