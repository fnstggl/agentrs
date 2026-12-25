"""Adapter: Crucible's hidden mechanisms (written for another project, unchanged) as worlds. Trusted. Only families of Crucible's train and val splits.

Levels = up to 6 gauges, standardised by their spread under random settings; controls = up to 5 levers in [-1, 1] around their defaults.
"""
from __future__ import annotations

import os
import sys

import numpy as np

ALLOWED = {"scm_delay", "scm_delay_gate", "scm_invu", "tech_pipeline"}


def _lib():
    p = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "crucible", "src")
    if os.path.isdir(p) and os.path.abspath(p) not in sys.path:
        sys.path.append(os.path.abspath(p))
    from crucible.mechanisms import base, sim
    sim.ensure_engines()
    return base, sim


class Rig:
    def __init__(self, family, seed, noise_seed):
        if family not in ALLOWED:
            raise PermissionError(f"{family} is not an open Crucible family")
        base, sim = _lib()
        self.mech, self.sim_cls = base.make_mechanism(family, seed), sim.MechSim
        r = np.random.default_rng(seed)
        s = self._sim(noise_seed)
        lv = s.engine.levers(0)
        self.levers = [lv[i] for i in sorted(r.permutation(len(lv))[:5])]
        self.m = len(self.levers)
        g = [x.name for x in s.engine.gauges(0)]
        for _ in range(12):
            rest = s.step([{}]).readings[0]
        self.snap = s.snapshot()
        R = []
        for q in range(6):                                                     # spread of the gauges under random settings (instrument calibration)
            R.append(self._raw(s, r.uniform(-1, 1, (1, self.m)).repeat(10, 0), g))
        R = np.concatenate(R)
        ok = [i for i in np.argsort(-(R.std(0) / (np.abs(R.mean(0)) + 1e-9))) if R[:, i].std() > 1e-9][:6]
        ok = sorted(ok)
        self.names, self.mu, self.sd = [g[i] for i in ok], R.mean(0)[ok], R.std(0)[ok]
        self.n = len(ok)
        self.y0 = (np.array([rest[k] for k in self.names]) - self.mu) / self.sd

    def _sim(self, seed):
        s = self.sim_cls(self.mech, seed)
        s.reset()
        return s

    def _set(self, u):
        d = {}
        for l, x in zip(self.levers, u):
            x = float(np.clip(x, -1, 1))
            v = l.default + (x * (l.hi - l.default) if x > 0 else -x * (l.lo - l.default))
            d[l.name] = int(round(v)) if l.integer else v
        return d

    def _raw(self, s, U, names):
        s.restore(self.snap)
        return np.array([[r.readings[0][k] for k in names] for r in (s.step([self._set(u)]) for u in U)], float)

    def run(self, U, seeds):
        out = 0
        for q in seeds:
            out = out + self._raw(self._sim(q), U, self.names) / len(seeds)
        return np.concatenate([self.y0[None], (out - self.mu) / self.sd])
