"""Engine D, confirmation only: a reaction network integrated by an adaptive stiff solver (scipy LSODA). Trusted.

Written separately from engines A and B: no shared stepping code, other state variables, saturating kinetics (Hill, Michaelis-Menten), and a slow
hidden enzyme in the second family. Never used in training, selection or design of any learner.
"""
from __future__ import annotations

import numpy as np

DT = 0.25


class Reactions:
    kind = "lvl"
    C = 1
    dt = DT

    def __init__(self, family: str, p: dict):
        self.family, self.p, self.N = family, p, p["N"]

    def run(self, act: dict, reg: int = 0, nsub: int = 0, rtol: float = 1e-6):
        """The controls are constant on stretches; each stretch is handed to the solver as a whole."""
        from scipy.integrate import odeint
        p, N = self.p, self.N
        if nsub == 20:                                                        # "step halving" for an adaptive solver: a tighter tolerance
            rtol = 1e-9
        B, T = act["u"].shape[:2]
        out = np.zeros((B, T + 1, N))
        enz = self.family == "enzyme"
        kh = p["k"] ** p["h"]
        for b in range(B):
            z = np.concatenate([np.maximum(act["y0"][b], 0), np.zeros(N)])
            out[b, 0] = z[:N]
            sig = np.concatenate([act[k][b].reshape(T, -1) for k in ("u", "clamp_on", "clamp", "adj")], 1)
            cuts = [0] + [t for t in range(1, T) if np.any(sig[t] != sig[t - 1])] + [T]
            for t0, t1 in zip(cuts[:-1], cuts[1:]):
                u, on, cl, W = act["u"][b, t0], act["clamp_on"][b, t0], act["clamp"][b, t0], p["W"] * act["adj"][b, t0]

                def f(z, _):
                    s = np.maximum(z[:N], 0)
                    sh = s ** p["h"]
                    drive = W @ (sh / (kh + sh))
                    prod = p["base"] + np.maximum(drive, 0) / (1 + np.maximum(-drive, 0))
                    kill = p["vmax"] * s / (p["km"] + s) + 0.2 * s
                    if enz:
                        kill = kill * (1 + p["en"] * z[N:])
                    ds = prod - kill + np.maximum(u, -5 * s) + on * 1.5 * (cl - s)
                    return np.concatenate([ds, (s - z[N:]) / p["tau"]])
                Z = odeint(f, z, np.arange(t1 - t0 + 1) * DT, rtol=rtol, atol=1e-8, mxstep=2000)
                out[b, t0 + 1:t1 + 1] = Z[1:, :N]
                z = Z[-1]
        return out


def draw_law(family: str, N: int, rng: np.random.Generator) -> dict:
    A = (rng.random((N, N)) < 0.45).astype(float)
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0)
    for i in range(1, N):
        A[i, i - 1] = A[i - 1, i] = 1
    return {"N": N, "A": A, "W": A * rng.normal(0, 1.0, (N, N)), "h": rng.uniform(1, 3), "k": rng.uniform(0.5, 1.2, N), "base": rng.uniform(0.05, 0.3, N),
            "vmax": rng.uniform(1.0, 2.2, N), "km": rng.uniform(0.3, 1.0, N), "en": rng.uniform(0.6, 1.5), "tau": rng.uniform(1.0, 2.5)}


FAMILIES = {"kinetics": {"memory": 0, "regime": 0, "types": 1}, "enzyme": {"memory": 1, "regime": 0, "types": 1}}
