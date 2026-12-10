"""K-D analytic check: a balanced permutive rule passes NO first-order signal from any single input position when the
other two inputs are uniform. out(p_a, p_b, p_c) = sum_{abc} p_a(a) p_b(b) p_c(c) onehot(T[a,b,c]).
d out / d p_x at uniform p_others, projected on the simplex tangent (sum dp = 0), should be exactly 0.
Also shows the gradient is NOT zero when the other inputs are one-hot (a known upstream)."""
import numpy as np
from dni.teams.D.tier2 import t2tape as T2

ep = T2.make({}, 0)
V = 6
for k, T in enumerate(ep.private["tables"]):
    O = np.eye(V)[T]                                   # (a, b, c, out)
    u = np.full(V, 1 / V)
    J = [np.einsum("abco,a,c->bo", O, u, u), np.einsum("abco,b,c->ao", O, u, u), np.einsum("abco,a,b->co", O, u, u)]
    proj = [j - j.mean(0, keepdims=True) for j in J]   # tangent of the simplex
    oh = np.eye(V)[0]
    Jk = np.einsum("abco,a,c->bo", O, oh, oh)
    print(f"primitive {k} ({ep.private['kinds'][k]}): max |projected Jacobian| at uniform neighbours "
          f"[mid {abs(proj[0]).max():.2e}, left {abs(proj[1]).max():.2e}, right {abs(proj[2]).max():.2e}]; "
          f"with one-hot neighbours (mid) {abs(Jk - Jk.mean(0)).max():.2f}")
