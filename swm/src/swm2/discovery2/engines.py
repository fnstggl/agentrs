"""Independent simulators (novelty level F): other solvers, other formulations, other authors' engines. Same outer interface as engine 1, nothing shared with it.

pendulum2   double pendulum from its Lagrangian (accelerations from numerically differentiated energies), scipy LSODA
glycolysis  stiff biochemical oscillator, scipy LSODA
clinic      event-by-event simulation of a multi-server queue network (counts), averaged over patients' random streams
epidemic    agent-based contagion on a contact graph (individuals, discrete chance)
old_*       laws of the first cycle, run by its own transport and particle engines through an adapter
crucible_*  hidden mechanisms written for an earlier project, run by its own engine
"""
from __future__ import annotations

import numpy as np

IND = {}


def ind(cls, ops, split="confirm"):
    def deco(fn):
        IND[fn.__name__] = {"make": fn, "cls": cls, "ops": ops, "split": split}
        return fn
    return deco


def _ivp(rhs, y0, U, dt, T):
    """Each interval solved separately because the actuators jump between intervals."""
    from scipy.integrate import solve_ivp
    out, y = [y0.copy()], y0.copy()
    for t in range(T):
        s = solve_ivp(lambda _, z: rhs(z, U[t]), (0, dt), y, method="LSODA", rtol=1e-7, atol=1e-9)
        y = s.y[:, -1]
        out.append(y.copy())
    return np.array(out)


@ind("A", "lagrangian")
def pendulum2(r):
    m, l, g, c, b = r.uniform(.5, 1.5, 2), r.uniform(.6, 1.3, 2), r.uniform(.8, 2), r.uniform(.05, .3), r.uniform(.6, 1.4, 2)

    def lag(z):
        """Kinetic minus potential energy of many states at once, z [4,...]."""
        q, w = z[:2], z[2:]
        y1, vx1, vy1 = -l[0] * np.cos(q[0]), l[0] * np.cos(q[0]) * w[0], l[0] * np.sin(q[0]) * w[0]
        y2, vx2, vy2 = y1 - l[1] * np.cos(q[1]), vx1 + l[1] * np.cos(q[1]) * w[1], vy1 + l[1] * np.sin(q[1]) * w[1]
        return .5 * m[0] * (vx1 ** 2 + vy1 ** 2) + .5 * m[1] * (vx2 ** 2 + vy2 ** 2) - g * (m[0] * y1 + m[1] * y2)
    e, I = 1e-3, np.eye(4)
    S = np.array([(1, 1), (1, -1), (-1, 1), (-1, -1)], float)
    pts = np.concatenate([(e * (S[:, :1] * I[2 + i] + S[:, 1:] * I[v])) for i in range(2) for v in (2, 3, 0, 1)] + [np.array([1, -1.])[:, None] * e * I[i] for i in range(2)]).T

    def rhs(z, u):
        v = lag(z[:, None] + pts)
        H = (v[:32].reshape(2, 4, 4) @ np.array([1, -1, -1, 1.])) / (4 * e * e)                     # d2L/dw_i d(w1,w2,q1,q2)
        Lq = (v[32:].reshape(2, 2) @ np.array([1, -1.])) / (2 * e)
        w = z[2:]
        return np.concatenate([w, np.linalg.solve(H[:, :2], Lq - H[:, 2:] @ w - c * w + b * u)])
    return dict(N=4, M=2, run=lambda y0, U, dt, T, rr: _ivp(rhs, y0, U, dt, T), lo=np.array([-2, -2, -1, -1.]), hi=np.array([2, 2, 1, 1.]))


@ind("A", "autocatalysis_stiff")
def glycolysis(r):
    a, b, s, k = r.uniform(.05, .12), r.uniform(.45, .8), r.uniform(.3, .6), r.uniform(1, 3)

    def rhs(z, u):
        x, y, p = np.clip(z, 0, None)
        q = y * x ** 2
        return np.array([-x + a * y + q, b * (1 + s * u[0]) - a * y - q, k * (x - p)])
    return dict(N=3, M=1, run=lambda y0, U, dt, T, rr: _ivp(rhs, y0, U, dt * 2, T), lo=np.full(3, .1), hi=np.full(3, 2.))


@ind("G", "event_queue")
def clinic(r):
    lam, mu, c = r.uniform(3, 7), r.uniform(1, 2, 3), r.integers(2, 5, 3)

    def run(y0, U, dt, T, rr, reps=40):
        n = np.round(np.clip(np.tile(y0, (reps, 1)), 0, None) * 8)
        out = [n.mean(0) / 8]
        for t in range(T):
            left = np.full(reps, dt)
            while (left > 0).any():
                rate = np.stack([np.full(reps, lam * (1 + .8 * U[t, 0])), mu[0] * np.minimum(n[:, 0], c[0]), mu[1] * (1 + .5 * U[t, 1]) * np.minimum(n[:, 1], c[1]), mu[2] * np.minimum(n[:, 2], c[2])], 1)
                tot = rate.sum(1)
                w = rr.exponential(1, reps) / tot
                go = w < left
                left = np.where(go, left - w, 0.0)
                e = (rr.random(reps)[:, None] * tot[:, None] > np.cumsum(rate, 1)).sum(1)
                for k, d in enumerate(([1, 0, 0], [-1, 1, 0], [0, -1, 1], [0, 0, -1])):
                    n[go & (e == k)] += d
            out.append(n.mean(0) / 8)
        return np.array(out)
    return dict(N=3, M=2, run=run, chance=True, lo=np.zeros(3), hi=np.full(3, 2.))


@ind("F", "individuals")
def epidemic(r):
    n = 150
    p, g, w = r.uniform(.25, .6), r.uniform(.25, .7), r.uniform(.05, .3)
    A = (r.random((n, n)) < 8 / n) | (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) == 1)
    A = (A | A.T).astype(float)

    def run(y0, U, dt, T, rr, reps=6):
        f = np.clip(y0, 0, None) / max(np.clip(y0, 0, None).sum(), 1.0)
        out = np.zeros((T + 1, 2))
        for q in range(reps):
            s = np.zeros(n, int)
            k = rr.permutation(n)
            a = int(f[0] * n)
            s[k[:a]], s[k[a:a + int(f[1] * n)]] = 1, 2                               # 0 susceptible, 1 ill, 2 immune
            out[0] += [(s == 1).mean(), (s == 2).mean()]
            for t in range(T):
                for _ in range(2):
                    h, z = dt / 2, rr.random(n)
                    inf = 1 - np.exp(-h * p * (1 + .7 * U[t, 0]) * (A @ (s == 1)))
                    s = np.where((s == 0) & (z < inf), 1, np.where((s == 1) & (z < 1 - np.exp(-h * g)), 2, np.where((s == 2) & (z < 1 - np.exp(-h * w)), 0, s)))
                out[t + 1] += [(s == 1).mean(), (s == 2).mean()]
        return out / reps
    return dict(N=2, M=1, run=run, chance=True, lo=np.zeros(2), hi=np.full(2, .6), dt=.4)


def _old_fields(family):
    def make(r):
        from ..discovery import engine_fields as EB
        n = 4
        p = EB.draw_law(family, n, r)
        sim = EB.Fields(family, p)
        A = p["A"] if "A" in p else np.ones((n, n)) - np.eye(n)

        def run(y0, U, dt, T, rr):
            u = np.zeros((1, T, n))
            u[0, :, :2] = 1.5 * U
            return sim.run({"y0": y0[None], "u": u, "clamp": np.zeros((1, T, n)), "clamp_on": np.zeros((1, T, n)), "adj": np.repeat(A[None, None], T, 1)}, 0, 10)[0]
        return dict(N=n, M=2, run=run, lo=np.zeros(n), hi=np.full(n, 1.6), dt=sim.dt)
    return make


def _old_bodies(family):
    def make(r):
        from ..discovery import engine_bodies as EA
        p = EA.draw_law(family, 2, r)
        sim = EA.Bodies(family, p)

        def run(z, U, dt, T, rr):
            u = np.zeros((1, T, 2, 2))
            u[0, :, 0] = 1.5 * U
            X, V = sim.run({"x0": z[:4].reshape(1, 2, 2), "v0": z[4:].reshape(1, 2, 2), "u": u, "pres": np.ones((1, T, 2))}, 0, 10)
            return np.concatenate([X[0].reshape(T + 1, 4), V[0].reshape(T + 1, 4)], 1)
        return dict(N=8, M=2, run=run, lo=np.array([-1.2, -1.2, .3, .3, -.4, -.4, -.4, -.4]), hi=np.array([-.3, -.3, 1.2, 1.2, .4, .4, .4, .4]), dt=sim.dt)
    return make


def _crucible(family):
    def make(r):
        from ..discovery import engine_crucible as EF
        rig = EF.Rig(family, int(r.integers(1, 100000)), int(r.integers(1, 2 ** 30)))
        return dict(N=rig.n, M=rig.m, run=lambda y0, U, dt, T, rr: rig.run(U, [int(rr.integers(1, 2 ** 30))]), lo=rig.y0, hi=rig.y0, fixed=True, dt=1.0, T=16, T_long=24, chance=True, sigma=.02)
    return make


for _f, _s in (("nlperm", "dev"), ("store", "dev"), ("thermal", "confirm"), ("budget", "confirm")):
    IND["old_" + _f] = {"make": _old_fields(_f), "cls": "D", "ops": "first_cycle_" + _f, "split": _s}
for _f, _s in (("power", "dev"), ("gyro", "confirm")):
    IND["old_" + _f] = {"make": _old_bodies(_f), "cls": "B", "ops": "first_cycle_" + _f, "split": _s}
for _f in ("scm_delay", "scm_delay_gate"):
    IND["crucible_" + _f] = {"make": _crucible(_f), "cls": "C", "ops": "crucible_" + _f, "split": "confirm"}
