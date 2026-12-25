"""Engine E (coupled, confirmation only): bodies that leave a trace in a field and are pushed by it. Trusted.

Moving bodies deposit a substance on a 24x24 grid; it spreads and decays there; every body is pushed along or against the local slope. Two processes that are
separable elsewhere (motion, transport) now interact. The field is never shown. Bodies: semi-implicit Euler with bilinear exchange with the grid.
"""
from __future__ import annotations

import numpy as np

DT, G, HALF = 0.1, 24, 3.6


class Wake:
    kind = "kin"
    C = 2
    dt = DT
    family = "wake"

    def __init__(self, p):
        self.p, self.N = p, p["N"]

    def run(self, act, reg=0, nsub=10):
        p = self.p
        x, v = act["x0"].copy(), act["v0"].copy()
        B, T, N = act["u"].shape[:3]
        h, dx = DT / nsub, 2 * HALF / G
        c = np.zeros((B, G, G))
        X, V = [x.copy()], [v.copy()]
        bi = np.arange(B)[:, None]
        for t in range(T):
            u, pr = act["u"][:, t], act["pres"][:, t]
            for _ in range(nsub):
                s = np.clip((x + HALF) / dx - 0.5, 0, G - 1.001)
                i = s.astype(int)
                f = s - i
                w = [((1 - f[..., 0]) * (1 - f[..., 1]), 0, 0), (f[..., 0] * (1 - f[..., 1]), 1, 0), ((1 - f[..., 0]) * f[..., 1], 0, 1), (f[..., 0] * f[..., 1], 1, 1)]
                pc = np.pad(c, ((0, 0), (1, 1), (1, 1)), mode="edge")
                gx, gy = (pc[:, 2:, 1:-1] - pc[:, :-2, 1:-1]) / (2 * dx), (pc[:, 1:-1, 2:] - pc[:, 1:-1, :-2]) / (2 * dx)
                ax = sum(q * gx[bi, i[..., 0] + a, i[..., 1] + b] for q, a, b in w)
                ay = sum(q * gy[bi, i[..., 0] + a, i[..., 1] + b] for q, a, b in w)
                v = v + h * (p["pull"] * np.stack([ax, ay], -1) - p["gam"] * v + u) * pr[..., None]
                x = x + h * v * pr[..., None]
                lap = (pc[:, 2:, 1:-1] + pc[:, :-2, 1:-1] + pc[:, 1:-1, 2:] + pc[:, 1:-1, :-2] - 4 * c) / dx ** 2
                c = c + h * (p["D"] * lap - c / p["tau"])
                for q, a, b in w:
                    np.add.at(c, (np.broadcast_to(bi, q.shape), i[..., 0] + a, i[..., 1] + b), h * p["dep"] * q * pr / dx ** 2)
            X.append(x.copy())
            V.append(v.copy())
        return np.stack(X, 1), np.stack(V, 1)


def draw_law(N, r):
    u = r.uniform
    return {"N": N, "pull": u(1.5, 4.0) * r.choice([-1, 1]), "gam": u(0.1, 0.6), "D": u(0.15, 0.4), "tau": u(0.6, 2.0), "dep": u(0.8, 1.6)}
