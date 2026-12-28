"""Engine A: interacting bodies in the plane. Trusted; never imports the learner's term language.

Kick-drift-kick integration with ``nsub`` steps per observation. All arrays are [B, N, 2] (B = experiments run in parallel).
A family is a law: the mathematical form of the force plus any hidden state. Counts, noise, observability and layout are drawn separately.
"""
from __future__ import annotations

import numpy as np

DT = 0.1
EPS2 = 0.09


class Bodies:
    kind = "kin"
    C = 2
    dt = DT

    def __init__(self, family: str, p: dict):
        self.family, self.p, self.N = family, p, p["N"]
        self.has = frozenset(family.split("+"))                                # a composed family carries several mechanisms

    # ---- law ----
    def _aux0(self, B):
        N, f = self.N, self.has
        a = {}
        if f & {"trail", "trail_twin", "yield_twin"}:
            a["M"] = np.zeros((B, N, 2))
        if "encounter" in f:
            a["E"] = np.zeros((B, N))
        if "thermal" in f:
            a["H"] = np.zeros((B, N))
        return a

    def _acc(self, x, v, a, u, pres, reg, hist, k):
        """Acceleration at positions x. ``pres`` [B,N] 1 if present, ``reg`` law regime, ``hist`` past positions (retarded law)."""
        p, f = self.p, self.has
        src = x
        if "retarded" in f:
            src = hist[(k - p["lag"]) % len(hist)] if k >= p["lag"] else hist[0]
        d = src[:, None, :, :] - x[:, :, None, :]                       # d[b,i,j] = x_j - x_i
        r2 = (d ** 2).sum(-1)
        idx = np.arange(self.N)
        r2[:, idx, idx] = 1.0
        d[:, idx, idx] = 0.0
        r = np.sqrt(r2 + EPS2)
        m = pres[:, :, None] * pres[:, None, :]
        c = p["c"]
        cc = c[None, :, None] * c[None, None, :]
        g = p["g"]
        if "regime" in f and reg:
            g = p["g2"]
        if "encounter" in f:
            fl = 1.0 - 2.0 / (1.0 + np.exp(-(a["E"] - p["E0"]) / 0.03))      # the charge of a body flips after enough contact
            cc = cc * fl[:, :, None] * fl[:, None, :]
        if "thermal" in f:
            cc = cc * (1.0 + p["kap"] * 0.5 * (a["H"][:, :, None] + a["H"][:, None, :]))
        if "gate3" in f:                                                       # a pair interacts only while a third body is close to either of them
            w = np.exp(-r2 / 0.8) * m
            w[:, idx, idx] = 0
            third = w.sum(2)[:, :, None] + w.sum(2)[:, None, :] - 2 * w
            cc = cc / (1 + np.exp(-(third - p["th3"]) / 0.12))
        if "screened" in f:
            mag = -g * cc * np.exp(-r / p["lam"]) * (1 + r / p["lam"]) / r2_soft(r2)
        elif "contact" in f:
            over = np.clip(p["rc"] - np.sqrt(r2 + 1e-9), 0, None)
            mag = -p["stiff"] * over + g / r2_soft(r2)                        # repulsion on contact, weak attraction at range
        else:
            mag = -g * cc / r ** p["n"]
        F = (mag / r * m)[..., None] * d
        if "screened" in f:                                                    # sideways push that depends on the source
            tr = np.stack([-d[..., 1], d[..., 0]], -1)
            F = F + (p["swirl"][None, None, :] * np.exp(-r / p["lam"]) / r * m)[..., None] * tr
        if "contact" in f:                                                     # dissipation along the line of centres
            dv = v[:, None, :, :] - v[:, :, None, :]
            F = F + (p["damp"] * (over > 0) * m)[..., None] * dv
        acc = F.sum(2)
        s = np.sqrt((v ** 2).sum(-1, keepdims=True))
        gam = p["gam2"] if ("regime" in f and reg) else p["gam"]
        if "density" in f:                                                     # crowding: response of a body grows with the number of close neighbours, beyond a threshold
            w = np.exp(-r2 / 0.8) * m
            w[:, idx, idx] = 0
            acc = acc * (1 + p["crowd"] / (1 + np.exp(-(w.sum(2) - p["rho0"]) / 0.1)))[..., None]
        acc = acc - gam * v if "screened" not in f else acc - gam * s * v
        if "gyro" in f:                                                        # push perpendicular to motion, and alignment with the motion of neighbours
            acc = acc + p["spin"] * np.stack([-v[..., 1], v[..., 0]], -1)
            w = np.exp(-r2 / 1.5) * m
            acc = acc + p["align"] * (w[..., None] * (v[:, None, :, :] - v[:, :, None, :])).sum(2)
        if "terrain" in f:                                                     # direction-dependent friction and an invisible region that pushes
            q = x - p["spot"][None, None]
            acc = acc - p["aniso"][None, None] * v + p["bump"] * np.exp(-0.5 * (q ** 2).sum(-1, keepdims=True) / p["width"] ** 2) * q
        if "yield_twin" in f:                                                  # identical inside the legal range of drives
            un = np.sqrt((u ** 2).sum(-1, keepdims=True))
            acc = acc + u * np.where(un > p["ulim"], p["post"], 1.0)
        elif "trail_twin" in f:
            acc = acc + p["gain"] * u
        else:
            acc = acc + u
        if "M" in a and "trail" in f:                                          # past forcing left a decaying field that pushes neighbours too
            w = p["reach"] * np.exp(-r / 1.0) * m
            acc = acc + p["kap"] * (a["M"] + (w[..., None] * a["M"][:, None, :, :]).sum(2))
        return acc * pres[..., None], r2, m

    def _aux(self, a, x, v, u, r2, m, h):
        p, f = self.p, self.has
        if "trail" in f:
            a["M"] = a["M"] + h * (u - a["M"]) / p["tau"]
        if "encounter" in f:
            near = (np.sqrt(r2) < p["rc"]) * m
            near[:, np.arange(self.N), np.arange(self.N)] = 0
            a["E"] = a["E"] + h * near.sum(2)
        if "thermal" in f:
            s2 = (v ** 2).sum(-1)
            ex = np.exp(-r2) * m
            ex[:, np.arange(self.N), np.arange(self.N)] = 0
            a["H"] = a["H"] + h * (p["heat"] * s2 - a["H"] / p["tau"] + p["cond"] * (ex * (a["H"][:, None, :] - a["H"][:, :, None])).sum(2))

    # ---- run ----
    def run(self, act: dict, reg: int = 0, nsub: int = 10):
        """act: x0,v0 [B,N,2]; u [B,T,N,2]; pres [B,T,N]. Returns x, v [B,T+1,N,2] at observation times."""
        x, v = act["x0"].copy(), act["v0"].copy()
        B, T = act["u"].shape[:2]
        h = DT / nsub
        a = self._aux0(B)
        nh = max(1, int(self.p.get("lag_t", 0) / h)) + 2
        self.p["lag"] = nh - 2
        hist = np.repeat(x[None], nh, 0) if "retarded" in self.has else None
        X, V = [x.copy()], [v.copy()]
        k = 0
        for t in range(T):
            u, pres = act["u"][:, t], act["pres"][:, t]
            ac, r2, m = self._acc(x, v, a, u, pres, reg, hist, k)
            for _ in range(nsub):
                vh = v + 0.5 * h * ac
                x = x + h * vh * pres[..., None]
                k += 1
                if hist is not None:
                    hist[k % nh] = x
                self._aux(a, x, vh, u, r2, m, h)
                ac, r2, m = self._acc(x, vh, a, u, pres, reg, hist, k)
                v = vh + 0.5 * h * ac
            X.append(x.copy())
            V.append(v.copy())
        return np.stack(X, 1), np.stack(V, 1)


def r2_soft(r2):
    return r2 + EPS2


def draw_law(family: str, N: int, rng: np.random.Generator) -> dict:
    """Hidden constants. Couplings are kept in a range where bodies visibly deflect each other but do not scatter chaotically."""
    u = rng.uniform
    c = rng.choice([-1.0, 1.0, 0.5, 1.5], N)
    p = {"N": N, "c": c, "g": u(0.5, 1.2), "n": u(1.0, 3.0), "gam": u(0.1, 0.6)}
    f = frozenset(family.split("+"))
    if "screened" in f:
        p.update(lam=u(0.5, 1.2), swirl=u(-1.0, 1.0, N), gam=u(0.1, 0.4))
    if "contact" in f:
        p.update(rc=u(0.8, 1.1), stiff=u(6, 14), damp=u(0.5, 2.0), g=u(0.2, 0.6))
    if "trail" in f:
        p.update(tau=u(0.5, 1.4), kap=u(0.8, 1.8) * rng.choice([-1, 1]), reach=u(0.3, 0.9), g=u(0.3, 0.8))
    if "regime" in f:
        p.update(g2=-p["g"] * u(0.6, 1.2), gam2=u(0.1, 1.2))
    if "encounter" in f:
        p.update(rc=u(0.8, 1.0), E0=u(0.15, 0.35), g=u(0.6, 1.2))
    if "retarded" in f:
        p.update(lag_t=u(0.2, 0.5), n=u(1.0, 2.0))
    if "thermal" in f:
        p.update(heat=u(0.4, 0.9), tau=u(0.8, 2.0), kap=u(0.5, 1.2), cond=u(0.2, 1.0))
    if "gyro" in f:
        p.update(spin=u(0.6, 1.8) * rng.choice([-1, 1]), align=u(0.2, 0.9))
    if "terrain" in f:
        p.update(spot=u(-0.8, 0.8, 2), bump=u(0.8, 2.0) * rng.choice([-1, 1]), width=u(0.5, 0.9), aniso=np.array([u(0.0, 0.3), u(0.7, 1.6)])[rng.permutation(2)])
    if "gate3" in f:
        p.update(th3=u(0.35, 0.7), g=u(1.0, 1.8), n=u(1.0, 2.0))
    if "density" in f:
        p.update(rho0=u(0.35, 0.7), crowd=u(1.0, 2.5), g=u(0.6, 1.2))
    return p


FAMILIES = {  # family -> facts for the evaluator (never shown to a learner)
    "power": {"memory": 0, "regime": 0, "types": 1}, "screened": {"memory": 0, "regime": 0, "types": 1},
    "contact": {"memory": 0, "regime": 0, "types": 0}, "trail": {"memory": 1, "regime": 0, "types": 1},
    "regime": {"memory": 0, "regime": 1, "types": 1}, "encounter": {"memory": 1, "regime": 0, "types": 1},
    "retarded": {"memory": 1, "regime": 0, "types": 1}, "thermal": {"memory": 1, "regime": 0, "types": 1},
    "gyro": {"memory": 0, "regime": 0, "types": 1}, "terrain": {"memory": 0, "regime": 0, "types": 1},
    "gate3": {"memory": 0, "regime": 0, "types": 1}, "density": {"memory": 0, "regime": 0, "types": 1},
    "screened+trail": {"memory": 1, "regime": 0, "types": 1}, "gyro+contact": {"memory": 0, "regime": 0, "types": 1},
}
