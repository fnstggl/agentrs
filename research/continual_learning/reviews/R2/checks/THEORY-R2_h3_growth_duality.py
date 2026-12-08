"""THEORY-R2 check on H3 (PROPOSAL §2: Prop A7, Thm A3 'duality', Prop A5 capacity constant).

 (A7) "The existing basis stays valid only if h_new(p) = 0 for all p ('silent birth': incoming weights in the
      annihilator of layer l's protected inputs -- impossible precisely when layer l's protected span is full, i.e.
      when growth is needed)".  For ReLU units silence is an INEQUALITY: relu(w.u) = 0 iff w.u <= 0.  With the bias
      coordinate, w = (v, c) is silent on all protected site inputs iff v.h(p) + c <= 0 for all p, which is
      possible with a full protected span; it is active on a new input iff that input's site representation lies
      outside the convex hull of the protected ones (ICL_EXTENSIONS Q3.4, FORGETTING_THEORY Prop 2.9).
      Executable: ReLU MLP 2-3-1, 6 protected inputs (layer-1 site span full: rank 3 = d0 + 1), add one silent
      ReLU unit, fit a new target exactly; protected outputs are BITWISE identical (exact zeros, Lemma Z).
 (A3) Upper bound correct.  The "duality" (changing a new input that 'looks old' disturbs old test inputs) is not
      implied by an upper bound.  Corrected statement for a linear site [THM-ours, proof in THEORY-R2.md]:
      with residuals r(x) = (I - Pi) u(x) and Sigma = E_old[r r^T], any Delta has
          E_old ||Delta r(x)||^2 >= ||Delta r_new||^2 / (r_new^T Sigma^+ r_new)   if r_new in range(Sigma),
      and if r_new is not in range(Sigma) there is Delta with Delta r_new != 0 and E_old||Delta r(x)||^2 = 0.
      We verify the inequality on random Delta, its tightness, and the escape case.
 (A5) "slot capacity is ~ D/k protected inputs with random supports": the expected number of protected random
      k-supports before a new input has no free column is ~ (D/k) ln k (balls-in-bins; cf. H2 Prop 3, (D/k) H_k).

Run (from the research root):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src taskset -c 51 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/THEORY-R2_h3_growth_duality.py
"""
import json
import os

import numpy as np

OUT = os.path.splitext(os.path.abspath(__file__))[0]
res = {}
relu = lambda z: np.maximum(z, 0.0)

# ---------------------------------------------------------------- (A7) silent ReLU birth with a full protected span
rng = np.random.default_rng(0)
d0, w = 2, 3
W1 = rng.normal(size=(w, d0 + 1)); W2 = rng.normal(size=(1, w + 1))
P = rng.uniform(-1, 1, size=(6, d0))                          # 6 protected inputs (> d0 + 1)


def forward(X, W1, W2):
    U1 = np.concatenate([X, np.ones((len(X), 1))], 1)
    H = relu(U1 @ W1.T)
    U2 = np.concatenate([H, np.ones((len(X), 1))], 1)
    return (U2 @ W2.T)[:, 0], U1, U2


f_old, U1, U2 = forward(P, W1, W2)
rank_site1 = int(np.linalg.matrix_rank(U1))
x_new = np.array([[3.0, 3.0]])                                 # outside the convex hull of the protected inputs
y_new = 5.0
# silent unit: incoming weights v, c with v.p + c <= -margin for every protected p, and v.x_new + c > 0
v = x_new[0] / np.linalg.norm(x_new[0])
c = -(P @ v).max() - 0.1                                       # every protected input strictly inactive
assert (P @ v + c < 0).all() and (x_new @ v + c > 0).all()
W1n = np.concatenate([W1, np.concatenate([v, [c]])[None, :]], 0)
f_cur_new = forward(x_new, W1, W2)[0][0]
a_new = relu(x_new @ v + c)[0]
W2n = np.concatenate([W2[:, :w], [[(y_new - f_cur_new) / a_new]], W2[:, w:]], 1)   # outgoing weight of the new unit
f_old_after, _, U2n = forward(P, W1n, W2n)
f_new_after = forward(x_new, W1n, W2n)[0][0]
res["A7_silent_relu_birth"] = {
    "protected_inputs": len(P), "layer1_site_dim": d0 + 1, "layer1_protected_rank": rank_site1,
    "layer1_span_full": rank_site1 == d0 + 1,
    "new_unit_activation_on_protected": relu(P @ v + c).tolist(),
    "protected_outputs_bitwise_identical": bool(np.all(f_old_after.view(np.uint64) == f_old.view(np.uint64))),
    "new_input_target": y_new, "new_input_output_after": float(f_new_after),
    "next_site_protected_rank_before_after": [int(np.linalg.matrix_rank(U2)), int(np.linalg.matrix_rank(U2n))],
    "next_site_nullity_before_after": [int(U2.shape[1] - np.linalg.matrix_rank(U2)),
                                       int(U2n.shape[1] - np.linalg.matrix_rank(U2n))],
}

# ---------------------------------------------------------------- (A3) corrected duality: leverage lower bound
g = np.random.default_rng(1)
D, r_old, n_old = 12, 5, 4000
Bas = np.linalg.qr(g.normal(size=(D, D)))[0]
Rold = (g.normal(size=(n_old, r_old)) * np.array([3, 2, 1, 0.5, 0.1])) @ Bas[:, :r_old].T   # residuals of old-task inputs
Sigma = Rold.T @ Rold / n_old
Sp = np.linalg.pinv(Sigma, rcond=1e-10)
r_in = Bas[:, :r_old] @ g.normal(size=r_old)                   # new input's residual inside range(Sigma)
lev = float(r_in @ Sp @ r_in)
ratios = []
for s in range(200):
    Delta = g.normal(size=(3, D))
    lhs = np.mean(np.sum((Rold @ Delta.T) ** 2, 1))
    rhs = np.sum((Delta @ r_in) ** 2) / lev
    ratios.append(lhs / rhs)
Delta_star = np.outer(g.normal(size=3), Sp @ r_in)           # tight direction
lhs_s = np.mean(np.sum((Rold @ Delta_star.T) ** 2, 1)); rhs_s = np.sum((Delta_star @ r_in) ** 2) / lev
r_out = Bas[:, r_old]                                         # residual outside range(Sigma)
Delta_esc = np.outer(np.ones(3), r_out)
res["A3_duality_corrected"] = {
    "min_ratio_lhs/rhs_over_200_random_Delta (must be >= 1)": float(min(ratios)),
    "tight_Delta_ratio (=1)": float(lhs_s / rhs_s),
    "escape_case_change_on_new": float(np.linalg.norm(Delta_esc @ r_out)),
    "escape_case_mean_sq_change_on_old": float(np.mean(np.sum((Rold @ Delta_esc.T) ** 2, 1))),
}

# ---------------------------------------------------------------- (A5) slot capacity constant
cap = []
for Dc, k in ((512, 16), (2048, 16), (2048, 64)):
    hk = sum(1.0 / j for j in range(1, k + 1))
    first_blocked, all_blocked_typ = [], []
    for s in range(20):
        r = np.random.default_rng(100 + s)
        frozen = np.zeros(Dc, bool)
        n = 0
        while True:
            # expected free columns of a fresh random support: k * (1 - frozen fraction); stop when < 1
            if k * (1 - frozen.mean()) < 1:
                break
            frozen[r.choice(Dc, k, replace=False)] = True
            n += 1
        all_blocked_typ.append(n)
    cap.append({"D": Dc, "k": k, "protected_until_typical_new_input_has_<1_free_column": float(np.mean(all_blocked_typ)),
                "D/k (H3 A5)": Dc / k, "(D/k) ln k": Dc / k * np.log(k), "(D/k) H_k": Dc / k * hk})
res["A5_capacity_constant"] = cap

with open(OUT + ".json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
