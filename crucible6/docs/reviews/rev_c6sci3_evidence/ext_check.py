import json, sys
import numpy as np
from scipy.stats import beta
EV = sys.argv[1]
def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi
for t, c in (("thermal", "G-P1_wait_only"), ("thermal", "L-P1_wait_only"), ("ignition", "G-P1_wait_only"),
             ("ignition", "L-P1_wait_only"), ("thermal", "L-P4_wait_only"), ("ignition", "L-P4_wait_only")):
    z = np.load(f"{EV}/records_{t}.npz")
    q = z[f"{c}|wait_only:lfc"] == 1
    i = z[f"{c}|i"]
    assert np.array_equal(i, np.arange(len(i)))
    for lab, sl in (("first2000", slice(0, 2000)), ("fresh 2000-7999", slice(2000, None)), ("all", slice(None))):
        qq = q[sl]
        if qq.size == 0: continue
        k, n = int(qq.sum()), qq.size
        lo, hi = cp(k, n)
        sec = "HOLDS" if hi <= .0375 else ("VIOLATED" if lo > .0375 else "UNRESOLVED")
        print(f"{t:9s} {c:18s} {lab:16s} {100*k/n:5.2f}% [{100*lo:.2f}, {100*hi:.2f}] n={n} secondary={sec}")
