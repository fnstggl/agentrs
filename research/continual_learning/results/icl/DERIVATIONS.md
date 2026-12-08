# ICL-IMPL derivations (proofs behind the [THM-ours] tags in results/icl/REPORT.md)

Placed here because `theory/` is outside this agent's write scope; the coordinator may move it. Notation: task t has
data X_t (m_t x n), Y_t (m_t x k); X_{1:t} stacks tasks 1..t; u = unit roundoff (eps/2); `ICL` = ICL^dagger of
Peng, Giampouras & Vidal (ICML 2023), Definition 1, Eq. (2); CLR implementation = their Prop. 5 (Eqs. 7-8).

## D1. Under Assumption 1, the paper's CLR recursion returns exactly the min-norm joint least-squares solution

Claim. With K_0 = I, w_0 = 0 and the min-norm choice a_t = pinv(X_t K_{t-1}) r_t, r_t = Y_t - X_t w_{t-1} (as in the
proof of Prop. 5), if there is W* with X_i W* = Y_i for all i <= t, then
(i) K_t is an orthonormal basis of null(X_{1:t}); (ii) X_i w_t = Y_i for all i <= t; (iii) w_t = pinv(X_{1:t}) Y_{1:t},
i.e. the lambda -> 0+ limit of cumulative ridge (X^T X + lambda I)^{-1} X^T Y.

Proof (induction). (i) w = K_{t-1} a satisfies X_t w = 0 iff a in null(X_t K_{t-1}); so K_{t-1} * basis(null(Xbar_t))
spans null(X_{1:t-1}) cap null(X_t), and it is orthonormal as a product of orthonormal factors. (ii) W* - w_{t-1} lies in
null(X_{1:t-1}) = range(K_{t-1}) (by the induction hypothesis both solve tasks < t), so a* = K_{t-1}^T (W* - w_{t-1})
solves Xbar_t a = r_t exactly: the constrained minimum is 0 and the min-norm a_t attains it; old tasks are untouched
because X_i K_{t-1} = 0. (iii) a_t lies in range(Xbar_t^T) = K_{t-1}^T range(X_t^T), so
K_{t-1} a_t lies in the projection of rowspace(X_t) onto null(X_{1:t-1}), a subset of rowspace(X_{1:t}); with
w_{t-1} in rowspace(X_{1:t-1}) we get w_t in rowspace(X_{1:t}). The unique solution of X_{1:t} w = Y_{1:t} in the row
space is the min-norm solution. QED.

Without Assumption 1 the same recursion computes the lexicographic ("prioritised") least-squares solution:
w_t minimises L_t over argmin_{K_{t-1}} L_{t-1} over ... over argmin L_1 — earlier tasks have strict priority.
The violation is detectable at step t: gap_t := L_t(w_t) - min_w L_t(w) > 0 iff G_t does not meet K_{t-1}.

## D2. Span (primal) form = null (dual) form; old coefficients are frozen

With U_{t-1} an orthonormal basis of range(K_{t-1})^perp (U U^T + K K^T = I):
P := (I - U U^T) X_t^T = K (X_t K)^T. If X_t K = A S B^T (thin SVD) then P = (K B) S A^T is a thin SVD of P with
Q = K B. The paper's update K a_t = K B S^-1 A^T r_t = Q S^-1 A^T r_t. Hence
U_t = [U_{t-1}, Q_rho], C_t = [C_{t-1}; S_rho^-1 A_rho^T r_t], w_t = U_t C_t, and range(U_t) = range(K_t)^perp.
Only new coefficients are fitted: ICL^dagger for CLR is an expansion method whose width grows by rank(P) (the rank of
the genuinely novel input directions), the regression analogue of the paper's Remark 4 for CMF. Storage:
span r_t (n + k) floats; null n (n - r_t) + n k; min of the two <= n^2/2 + n k (the paper's App. G switch rule).

## D3. Floating-point error of a sequentially grown basis: additive part, MULTIPLICATIVE part, thresholds

Notation: E = exact basis of the true row space seen so far; theta_t = ||(I - E E^T) U_t||_2 = how far the computed
span has left the true one (span form; for the null form ||E^T K_t||). kappa_t = ||X_t|| / s_rho(P_t) is the step
condition number of an accepted step (s_rho = smallest accepted singular value of the novel part P_t).

(a) Additive (rounding) part. A backward-stable SVD of P_t (or of X_t K) is exact for a perturbation of norm
<= c u ||X_t||; by Wedin the accepted directions are then off by <= c u kappa_t. Alone this gives theta_t <= c u D_t,
D_t := sum_s kappa_s (tracked online as `.drift`).

(b) Multiplicative part (found empirically in this work, E1b; derivation first-order). Let the new data row x lie in the
TRUE span with a genuinely new component of norm s = ||x|| / kappa. Then
P = (I - U U^T) x^T has the out-of-span component -(I - E E^T) U U^T x^T of norm <= theta_{t-1} ||x||, so the
normalised new direction q = P / ||P|| is off the true span by <= theta_{t-1} ||x|| / s = kappa_t theta_{t-1}:
            theta_t <= (1 + kappa_t) theta_{t-1} + c u kappa_t
            theta_T <= c u sum_s kappa_s prod_{s < j <= T} (1 + kappa_j)          (kappa_j >= 1 always).
The old basis error is AMPLIFIED by every accepted direction whose novel part is a small fraction of the input energy
(kappa >> 1). Exact arithmetic is unaffected (span([U, x]) is exact); the problem is that the novel direction is the
difference of two nearly equal vectors. Streams where novelty keeps arriving in small increments (the typical
continual-learning regime, `late_novelty`) therefore drift exponentially in the number of accepted directions
(observed: 1e-15 -> 2.4e-12 over 30 directions with kappa ~ 3-40, then a spurious direction accepted with
kappa ~ 2.6e12 and the learned span collapsed to an angle ~ 0.7 from the true one). Once the span is complete
(no more accepted directions) the drift stops. The same argument applies to the null form and to CMF (§3.2.2), whose
residual (I - K K^T) Y_t has the same structure — the paper's claim (App. F) that its approach has no orthogonality
issue is true for orthogonality but not for this span drift.

(c) Thresholds. Rank decisions must exceed the leakage of in-span data ~ theta_t ||X_t||. The paper-literal rule ("zero
singular values" = matrix_rank threshold max(m, q) eps ||X||) ignores theta_t. Our `c_drift` term
c_drift eps ||X_t|| D_t models only part (a); it removes the spurious constraints seen with a few accepted
directions (E1) but not the compounding of part (b) (E1b). A rigorous a-priori threshold from (b) grows like
prod (1 + kappa) and quickly becomes useless (it would reject everything).

(d) Remedy: re-anchoring on the Gram statistic (`anchor="gram"`). Keep S_t = sum_s X_s^T X_s (n^2 floats, the ridge
statistic) and after each accepted step reset U to the eigenvectors of S_t above c n eps ||S_t||. Summation error of
S is additive (<= c u sum_s ||X_s||^2), so by Davis-Kahan theta_t <= c u sum_s ||X_s||^2 / lambda_min^+(S_t): no
compounding, at the price of O(n^2) memory (the memory advantage of the r (n + k) basis is lost) and a squared
condition number in rank decisions (directions with relative singular value below ~ sqrt(n eps) ~ 1e-7 in float64
are not resolved). The lexicographic ICL solution is kept by C <- U_new^T w.

(d') Coefficients compound too. The new coefficients c_new = S_rho^-1 V^T r_t are fitted to a residual r_t that
already contains the accumulated error of w along the old directions; dividing by a small s_rho amplifies it by
kappa_t again. Re-anchoring U does not repair C. In float64 this stays at 1e-9 ... 3e-6 over 1,000 late-novelty tasks
(E1b span-gram), in float32 it does not (E1b float32 rows; an unregistered check with S kept in float64 — the current
code — still gave rel. errors 0.18 / 0.35 / 2.6e3 on three late-novelty runs). Under Assumption 1 the non-compounding
way to obtain the same solution is the truncated pseudo-inverse of the cumulative statistics, w = S^+ B (D1), i.e.
cumulative least squares — which needs the O(d^2) state anyway.

(e) Accuracy versus the joint solution when no spurious/missed rank occurs: err_w(t) <~ u (D_t + kappa(X_{1:t})) up to
an O(n) constant, used as the test tolerance n u (D_t + kappa_joint) for streams whose span completes early.
This is a first-order argument, not a rigorous a-priori bound; constants were set on dev seeds 100-105.

## D4. A computable slack for the paper's Relaxed Continual Learner^dagger (Def. 3) in linear-Gaussian regression

If Y_i = Z_i W* + E_i with E_i iid N(0, sigma^2) independent of Z_i, then L_i(W*) - c_i = ||P_i E_i||_F^2 with P_i the
projector onto range(Z_i) (rank rho_i), so (L_i(W*) - c_i) / sigma^2 ~ chi^2(rho_i k). The Laurent-Massart upper tail
P(chi^2_d - d >= 2 sqrt(d x) + 2 x) <= exp(-x) with x_i = log(i (i+1) / delta) and sum_i delta / (i (i+1)) < delta
gives: with probability >= 1 - delta, W* satisfies L_i(W*) <= c_i + eps_i for ALL i simultaneously (anytime), with
eps_i = sigma^2 (rho_i k + 2 sqrt(rho_i k x_i) + 2 x_i). Hence the relaxed program is feasible at every step and its
output satisfies the per-task guarantee L_i(w_t) - c_i <= eps_i for every past task (checked exactly in E5/tests).
(The paper's zeta(m, delta/T) is an O(.) uniform-convergence term; this is a concrete finite-sample instance for this
model class. The Laurent-Massart lemma is a standard result; its source was not fetched in this session.)
Representation cost: the feasible set is an intersection of t ellipsoids; we store one (d+k)^2 Gram matrix per task,
i.e. storage grows linearly in t. The aggregate relaxation sum_i L_i <= sum_i c_i + eps needs only O(d^2) (S, B, yy) —
its centre is cumulative least squares — but gives no per-task guarantee.

## D5. Energy-threshold ICL: a relaxation with a per-task bounded-forgetting guarantee and bounded storage

If at task i only singular directions of Xbar_i (resp. of P_i in the span form) above tau_i become constraints, then
||X_i K_i|| = s_{rho+1}(Xbar_i) <= tau_i, and K_s = K_i * (orthonormal factors) for s > i gives ||X_i K_s|| <= tau_i.
Every later change w_T - w_i lies in range(K_i), so ||X_i (w_T - w_i)|| <= tau_i ||w_T - w_i||, i.e.
|sqrt(L_i(w_T)) - sqrt(L_i(w_i))| <= tau_i ||w_T - w_i|| (<= 2 B tau_i if ||w|| <= B). Same statement for the span form
(new directions are orthogonal to U_i and ||(I - U_i U_i^T) X_i^T|| <= tau_i). Storage stays min(r, d - r) d + O(dk);
the guarantee is on the training constraints of each past task, with tau_i = rel ||Z_i|| chosen by the user.

## D6. Saturation and long-horizon plasticity

nullity_t = d - dim(sum_i rowspace(Z_i)). Under Assumption 1 with intrinsic rank r* (all inputs in an r*-dim
subspace) nullity_t >= d - r* for all t: every future compatible task is either fitted exactly (it has new directions
and nullity > 0 — guaranteed while r_t < r* <= d) or already predicted exactly (it lies in the span). Width and storage
are bounded by r* (n + k), independent of the number of tasks. Without Assumption 1 (target noise with generic inputs,
approximation error of a fixed encoder, conflicting tasks) every task adds rank min(m_t, nullity): K_t = {0} after
sum m_t >= d samples, and from then on L_t(w_t) = L_t(w_{t-1}) for every task: zero plasticity (Example 1
generalised). The number of tasks the hard ICL can absorb is <= d / (rank per task).

## D7. ICL versus cumulative ridge

Ridge on all data: W_lam = sum_j s_j^2 / (s_j^2 + lam) v_j v_j^T w_ICL under Assumption 1 (s_j, v_j: singular values /
right vectors of X_{1:t}), so ||W_lam - w_ICL|| <= lam / (s_min^2 + lam) ||w_ICL|| (s_min smallest non-zero): ridge with
lam > 0 never satisfies the ICL constraints exactly (forgets O(lam / s^2) of every task; vanishes as lam -> 0) and
ICL = lim_{lam -> 0+} ridge on compatible streams (D1). Without Assumption 1 ridge minimises the aggregate (weighted)
loss = the posterior mean of a Gaussian model; ICL is lexicographic. Under i.i.d. target noise the aggregate estimator
averages noise over all tasks, while ICL fixes each direction from the first task that excites it and never revises it
(Remark 6 "Remember = Forget"), so ICL's estimation error does not decrease after saturation.

## N1, N2. Noise-calibrated rank threshold

N1: for an m x p matrix G with iid N(0,1) entries, E s_max(G) <= sqrt(m) + sqrt(p) (Gordon) and s_max is 1-Lipschitz
w.r.t. the Frobenius norm, so P(s_max >= sqrt(m) + sqrt(p) + z) <= exp(-z^2 / 2) (Gaussian concentration). Threshold
sigma (sqrt(m) + sqrt(p) + z) => false expansion probability <= exp(-z^2/2) per update (z = 3: 1.1%; union bound over T
updates: take z = sqrt(2 log(T / delta))). Standard results; the textbook source was not fetched in this session.
N2: a direction accepted from signal + noise (noise norm <= tau_noise) is off by sin <= tau_noise / s_kept (Wedin,
first-order). The accumulated angle Theta_t = sum_s tau_noise_s / s_kept_s means the signal of a task inside the true
span leaks up to ||Y|| Theta_t into the residual; without the term c_leak ||Y|| Theta_t in the threshold the learner
expands on leakage (observed: rank 17 instead of 8 in the dev check of tests/test_icl_paper.py).
