"""K-T4b: RD-4(c) under the STRONGEST symmetric prior (uniform over ALL unit-weight histories with the same (S,B,n)).
Support z in {0,1,2,3}, tau=(1,z), g=z^2, 2 classes, counts per (class,point) in 0..2. For each history, T = least
squares of g on tau over that history's OLD data (the most favourable choice in RD-4a). Report the posterior mean
E[sum_{class 1} e | state] over fibres with >1 member."""
import itertools, numpy as np
sup = np.array([0., 1., 2., 3.]); fib = {}
for cnt in itertools.product(range(3), repeat=8):
    c = np.array(cnt).reshape(2, 4)
    if c.sum() < 3: continue
    nz = c.sum(0); z = np.repeat(sup, nz)
    X = np.c_[np.ones(len(z)), z]
    if np.linalg.matrix_rank(X) < 2: continue
    T = np.linalg.lstsq(X, z ** 2, rcond=None)[0]
    e_pt = sup ** 2 - np.c_[np.ones(4), sup] @ T          # residual at each support point
    key = (int(nz.sum()), float(nz @ sup), float(nz @ sup ** 2), int(c[1].sum()), float(c[1] @ sup))
    fib.setdefault(key, []).append(float(c[1] @ e_pt))   # sum over class-1 points of e
means = [np.mean(v) for v in fib.values() if len(v) > 1]
print("fibres with >1 member:", len(means), "| fraction with |posterior mean| > 1e-9:",
      round(float(np.mean(np.abs(means) > 1e-9)), 3), "| max |mean|:", round(float(np.max(np.abs(means))), 3))
