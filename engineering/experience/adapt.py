"""Carry forward the credibility of the old representation without a shift flag."""

import sys, json, time
import numpy as np
from dataclasses import replace
from revision import Controller
from plant import plant, _response, rollout
from memory import regress
from one_trial import choose, changed


class Forecaster(Controller):
    def __init__(self, W, b, strategy):
        super().__init__(W, b, "revise")
        self.strategy = strategy
        self.first = None
        self.credit = np.zeros(b)
        self.available = np.zeros(b)

    def observe(self, x, y, keep):
        # Before every new reading, evaluate what each hypothesis had predicted.
        # The initial paid observation is common and earns neither side credit.
        from revision import posterior

        if self.last is not None:
            p = (x * (posterior(self.logp) @ self.W)).sum(1)
            g = (x * self.st.m[:, :, 0]).sum(1)
            gain = (g - y) ** 2 - (p - y) ** 2
            self.credit += np.where(keep, np.clip(gain, -1, 1), 0)
            self.available += keep
        super().observe(x, y, keep)

    def __call__(self, options):
        forecast = super().__call__(options)
        if self.first is None:
            self.first = self.history[-1].copy()
        return forecast


def run(seed, b=16, steps=48):
    memory = plant(seed + 151500, 256)
    W = regress(memory[2], memory[3][:, :, None])[:, :, 0]
    _, _, X, _, Q, _, _, host = plant(seed + 573800, b * steps)
    rng = np.random.default_rng(177300 + seed)
    # Independent hidden schedules. A stay or a move, including random returns.
    order = rng.integers(0, 3, (steps, b))
    stay = rng.uniform(size=(steps, b)) > 0.105
    for j in range(1, steps):
        order[j, stay[j]] = order[j - 1, stay[j]]
    kinds = ("matched", "continuous", "rotation")
    coeff = host.coeff.copy()
    for i, kind in enumerate(kinds):
        mask = order.ravel() == i
        coeff[mask] = changed(host, kind, seed + 499000).coeff[mask]
    host = replace(host, coeff=coeff)
    actions = np.concatenate(
        [choose(W, x, q) for x, q in zip(np.split(X, steps), np.split(Q, steps))]
    )
    probes = X[np.arange(len(X)), actions]
    outcomes = _response(coeff, probes[:, None])[0][:, 0]
    out = {}
    for strategy in ("continual", "reset", "gaussian", "permuted"):
        trust = np.full(b, np.log(4.0))
        records = []
        for j in range(steps):
            sl = slice(j * b, (j + 1) * b)
            segment = replace(host, **{k: v[sl] for k, v in vars(host).items()})
            brain = Forecaster(W, b, strategy)
            if strategy == "gaussian":
                brain.policy = "gauss"
            brain.logodds = trust.copy()
            brain.observe(probes[sl], outcomes[sl], np.ones(b, bool))
            cost = rollout(segment, brain, record=brain.record)
            credit = brain.credit / brain.available.clip(1)
            if strategy in ("continual", "permuted"):
                trust = np.clip(0.65 * trust + 15 * credit, -5, 5)
                if strategy == "permuted":
                    trust = np.roll(trust, 1)
            records.append((cost, brain.first, credit))
        costs, mass, credit = np.stack(records).transpose(1, 0, 2)
        changes = np.ones_like(stay)
        changes[1:] = order[1:] != order[:-1]
        out[strategy] = dict(
            cost=costs.mean(),
            initial=costs[changes].mean(),
            stable=costs[~changes].mean(),
            by_mode=[costs[order == i].mean() for i in range(3)],
            trust=[mass[order == i].mean() for i in range(3)],
        )
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1])
    clock = time.process_time()
    out = run(seed)
    print(out)
    out["cpu"] = time.process_time() - clock
    with open(f"/tmp/adapt-{seed}.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))
