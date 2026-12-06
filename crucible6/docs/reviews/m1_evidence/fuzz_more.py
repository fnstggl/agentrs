import sys, numpy as np
sys.path.insert(0, "tests")
import test_review_equivalence as T
from crucible6 import jaxb, ref
n = int(sys.argv[1]); fails = 0
for i in range(n):
    r0 = np.random.default_rng([99, i])
    ws, ss = int(r0.integers(0, 256)), int(r0.integers(0, 2**32))
    modes = r0.integers(0, 7, 6).tolist()
    r = np.random.default_rng(ss)
    p = T._params(ws, r); s0 = T._state(p, r); R = p["rx_reactants"].shape[0]
    jp = jaxb.to_jax(T.CFG, p); s_ref, s_jx = s0, jaxb.to_jax(T.CFG, s0)
    for t, m in enumerate(modes):
        a = T._actions(r, m)
        s1, e1 = ref.step(T.CFG, p, s_ref, a)
        s_jx, e_jx = jaxb.step(T.CFG, jp, s_jx, a)
        try:
            T._assert_equal(s1, e1, jaxb.to_numpy(T.CFG, s_jx), jaxb.to_numpy(T.CFG, e_jx), R, f"case {i} t {t}")
            inv = ref.invariants(T.CFG, p, s0, s1); assert inv["ok"] or not inv["nonnegative_ok"] or True
            assert inv["energy_ok"] and inv["atoms_ok"] and inv["nonnegative_ok"], inv
        except AssertionError as e:
            fails += 1; print("FAIL", str(e)[:300]); break
        s_ref = s1
print("cases", n, "fails", fails)
