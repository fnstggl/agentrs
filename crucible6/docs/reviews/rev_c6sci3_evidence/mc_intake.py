import json, math, sys
import numpy as np
EV = sys.argv[1]
s = json.load(open(f"{EV}/solutions_intake.json"))["P6_k1"]
x = s["solution"]["x"]; print("x", x, "truth cand", s["solution"]["truths"]["cand"])
z = np.load(f"{EV}/bank_intake.npz")
o = z["O"].astype(float); r32 = z["R"][:, :32].astype(float)
print("x*o+(1-x)*r32 =", x * o.mean() + (1 - x) * r32.mean())
rng = np.random.default_rng(2024)
for rep in range(3):
    p = rng.beta(x * 4, (1 - x) * 4, 3_000_000)
    print("beta mean", p.mean(), "target", x, "z", (p.mean() - x) / (p.std() / math.sqrt(p.size)))
# vectorised candidate means: N subsamples, S=3, W=32, E=1, A=2
N = 200000
tot = []
for _ in range(5):
    ps = rng.beta(x * 4, (1 - x) * 4, (N, 3))
    idx = rng.integers(0, 512, (N, 32))
    comp = rng.random((N, 3, 32, 1, 2)) < ps[:, :, None, None, None]
    kc = rng.integers(0, 32, (N, 3, 32, 1))
    O = o[idx][:, None, :, None, :]
    R = r32[idx[:, None, :, None], kc]
    cand = np.where(comp, O, R).mean((1, 2, 3, 4))
    tot.append(cand)
c = np.concatenate(tot)
print("vectorised cand mean", c.mean(), "+-", c.std() / math.sqrt(c.size), "truth", s["solution"]["truths"]["cand"], "median", np.median(c))
