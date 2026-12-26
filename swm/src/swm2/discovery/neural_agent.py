"""The neural learner as a complete agent: same Lab, budget, prices and judge as the engineered learner. It never sees the world object or the judge."""
from __future__ import annotations

import numpy as np
import torch

from . import worlds as W
from .core import Ledger, rng_of
from .episodes import _run_arrays
from .learner import designed

ARR = ("y", "x", "u", "on", "cl", "adj", "pres")


def planned(c, T):
    """``worlds.canon`` arrays (experiment axis last) -> tensors with the experiment axis first."""
    f = lambda a: torch.tensor(np.moveaxis(np.asarray(a), -1, 0).copy(), dtype=torch.float32)
    y0 = f(c["y0"])
    return {"y0": y0, "x0": torch.zeros_like(y0) if c["x0"] is None else f(c["x0"]), "u": f(c["u"])[:, :T], "on": f(c["clamp_on"])[:, :T], "cl": f(c["clamp"])[:, :T],
            "adj": f(c["adj"])[:, :T], "pres": f(c["pres"])[:, :T]}


class NeuralAgent:
    """select: random | fixed | disagree. ``members``: beliefs from subsets of the runs, whose disagreement stands for what is not known yet."""

    def __init__(self, model, lab, rng, select="disagree", n=24, members=3, value=None, ledger=None):
        torch.set_num_threads(1)
        self.m, self.lab, self.rng, self.select, self.n, self.members, self.value = model, lab, rng, select, n, members, value
        self.spec, self.runs, self.led = lab.spec, [], ledger or Ledger()
        self.dt = torch.tensor([self.spec["dt"]], dtype=torch.float32)
        self.table = [self._belief([])]

    @torch.no_grad()
    def _belief(self, idx):
        """Coefficients [m,N,S,B] of beliefs built from the given lists of runs (all lists have the same length)."""
        if not idx or not idx[0]:
            N, S = self.spec["N"], self.spec["N"] + self.spec["M"] + 1
            t = torch.full((N, S), 1)
            t[torch.arange(N), torch.arange(N)] = 0
            t[:, N:N + self.spec["M"]] = 2
            t[:, -1] = 3
            c = self.m.fast.coef(self.m.fast.init(1, N, S, t))
            return c
        r = {k: torch.stack([torch.stack([torch.tensor(self.runs[i][k], dtype=torch.float32) for i in ix]) for ix in idx]) for k in ARR}
        c, s, _ = self.m.adapt(r, self.dt.repeat(len(idx)))[-1]
        return c * s.view(-1, 1, 1, 1)

    def freeze(self):
        return self.m, self.table[-1]

    def predict(self, frozen, canon, T):
        """Mean prediction for planned experiments from one belief (with the activations it was built on)."""
        m, table = frozen if isinstance(frozen, tuple) else (self.m, frozen)
        c = planned(canon, T)
        B = len(c["y0"])
        return m.rollout(table[:1].expand(B, -1, -1, -1), c, T, self.spec["dt"])

    def disagreement(self, acts):
        """Spread of the predictions of beliefs built from different parts of the evidence, relative to the size of the observed motion."""
        K, m = len(self.runs), self.members
        if K == 1:
            tabs = torch.cat([self.table[-1], self.table[0]])                  # one run: what it changed is what is uncertain
        else:
            out = self.rng.permutation(K)[:min(m, K)]
            tabs = self._belief([[i for i in range(K) if i != o] for o in out])
        T = self.spec["T"]
        c = W.canon(self.spec, acts, T)
        if self.lab.start is not None:
            c["y0"][0] = self.lab.start()[:, None]
        p = planned(c, T)
        B, q = len(acts), len(tabs)
        _, Y = self.m.rollout(tabs.repeat_interleave(B, 0), {k: v.repeat((q,) + (1,) * (v.dim() - 1)) for k, v in p.items()}, T, self.spec["dt"])
        Y = Y[:, :, self.spec["score_nodes"]].reshape(Y.shape[0], Y.shape[1], -1, q, B)
        sc = np.sqrt(np.mean([((r["y"] - r["y"][:1]) ** 2).mean() for r in self.runs])) + 1e-6
        self.led.add("model_rollouts", B * q)
        return np.sqrt(((Y - Y.mean(3, keepdims=True)) ** 2).mean((0, 1, 2, 3))) / sc

    def choose(self):
        left = self.spec["budget"] - self.lab.spent()
        if self.select == "fixed":
            a = designed(self.spec, len(self.runs), self.rng)
            return a if a["price"] <= left else None
        acts = [a for a in self.lab.sample(self.rng, self.n if self.select != "random" else 1) if a["price"] <= left]
        if not acts:
            acts = [a for a in self.lab.sample(self.rng, 12) if a["price"] <= left][:1]
            if not acts:
                return None
        if self.select == "random" or len(acts) == 1 or (not self.runs and self.value is None):
            return acts[0]
        with self.led.time("select"):
            d = self.disagreement(acts) if self.runs else np.zeros(len(acts))
            pr = np.array([a["price"] for a in acts])
            s = d / pr if self.value is None else self.value(self, acts, d, pr)
        return acts[int(np.argmax(s))]

    def absorb(self, a, tr):
        with self.led.time("update"):
            self.runs.append(_run_arrays(tr, self.spec["N"], self.spec["T"]))
            self.table.append(self._belief([list(range(len(self.runs)))]))

    def step(self):
        a = self.choose()
        if a is None:
            return False
        with self.led.time("experiment"):
            tr = self.lab.run(a)
        self.absorb(a, tr)
        return True


class GrowingAgent(NeuralAgent):
    """The same learner, which also tries at set moments to grow new activations for this world from its own runs, and adopts them only if they predict its newest run better.
    ``start``: (state of a small ``Slow`` network, strength), learned across worlds. Growth always restarts from the shared activations, so a wrong adoption is not final."""

    def __init__(self, model, lab, rng, select="disagree", start=None, when=(5, 8, 12), steps=8, lr=1e-2, **kw):
        from . import grow as GR
        super().__init__(model, lab, rng, select, **kw)
        self.base, self.when, self.g_steps, self.g_lr, self.adopted = model, when, steps, lr, []
        self.new, self.strength = GR.fresh(), 0.0
        if start is not None:
            self.new.load_state_dict({k: torch.tensor(v) for k, v in start["state"].items()})
            self.strength = start["strength"]

    def absorb(self, a, tr):
        from . import grow as GR
        super().absorb(a, tr)
        k = len(self.runs)
        if k in self.when:
            with self.led.time("grow"):
                ev = {q: torch.stack([torch.tensor(r[q], dtype=torch.float32) for r in self.runs])[None] for q in ARR}
                m, log = GR.grow2(self.base, self.new, ev, self.dt, self.g_steps, self.g_lr, True, self.strength)
                self.adopted.append((k, bool(log["adopted"])))
                if m is not self.m:
                    self.m = m
                    self.table[0] = self._belief([])
                    self.table[-1] = self._belief([list(range(k))])


def run_episode(model, world, judge, seed=0, select="disagree", history=None, budget=W.BUDGET, **kw):
    from .evaluate import area
    led = Ledger()
    lab = W.Lab(world, led, "full", budget)
    ag = (GrowingAgent if "start" in kw else NeuralAgent)(model, lab, rng_of("agent", seed, *world.key), select, ledger=led, **kw)
    snaps = [(0.0, ag.freeze())]
    if history is not None:
        for a, tr in history:
            ag.absorb(a, tr)
            snaps.append((tr["spent"], ag.freeze()))
    else:
        while ag.step():
            snaps.append((lab.spent(), ag.freeze()))
    errs, cache = [], {}
    for b in W.GRID:
        i = max(k for k, (s, _) in enumerate(snaps) if s <= b + 1e-9)
        reg = world.regime_at(b)
        if (i, reg) not in cache:
            x, y = ag.predict(snaps[i][1], judge.canon, world.T_long)
            cache[(i, reg)] = float(judge.errors(x, y, reg).mean())
        errs.append(cache[(i, reg)])
    _, y = ag.predict(snaps[-1][1], judge.menu_canon, world.T_long)
    reg = world.regime_at(W.GRID[-1])
    return {"e": [round(v, 5) for v in errs], "J": area(errs), "e_end": errs[-1], "regret": [judge.regret(y, q, reg) for q in (0, 1)], "runs": len(ag.runs), "family": world.family,
            "key": list(world.key), "seed": seed, "select": select, "adopted": getattr(ag, "adopted", None), "cost": led.dump()}
