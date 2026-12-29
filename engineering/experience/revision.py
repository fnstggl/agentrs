"""Revise a narrow prior during real control, using only public sensor changes."""

import sys, time, json
import numpy as np
from one_trial import changed, choose
from plant import plant, rollout, _response, _DT
from memory import regress, State


def posterior(l):
    u = np.exp(l - l.max(1, keepdims=True))
    return u / u.sum(1, keepdims=True)


class Controller:
    def __init__(self, W, b, policy, feedback=True):
        self.W = W
        self.policy = policy
        self.feedback = feedback
        self.last = None
        self.step = 0
        self.logp = np.zeros((b, len(W)))
        self.logodds = np.full(b, np.log(4.0))
        self.st = State(
            np.tile(W.mean(0), (b, 1))[:, :, None], np.tile(np.cov(W.T), (b, 1, 1)), 0.012
        )
        if policy == "scratch":
            self.st = State(
                np.zeros((b, W.shape[1], 1)), np.tile(np.eye(W.shape[1]), (b, 1, 1)), 0.012
            )
        self.history = []

    def observe(self, x, y, keep):
        # Score two rival explanations *before* either sees this transition.
        # The archive may be missing a mechanism. Its Gaussian relaxation
        # puts mass on combinations not recorded in past episodes.
        d = self.st.C @ x[:, :, None]
        var = (d[:, :, 0] * x).sum(1).clip(0) + self.st.noise
        residual = y - (self.st.m[:, :, 0] * x).sum(1)
        lp = -0.5 * (np.log(var) + residual**2 / var)
        err = (x @ self.W.T - y[:, None]) ** 2
        l = -0.5 * (np.log(0.035) + err / 0.035)
        logw = np.log(posterior(self.logp).clip(1e-100))
        z = logw + l
        best = z.max(1)
        marginal = best + np.log(np.exp(z - best[:, None]).sum(1))
        self.logodds += np.where(keep, marginal - lp, 0.0)
        self.logp += np.where(keep[:, None], l, 0.0)
        self.st.update(x * keep[:, None], y[:, None] * keep[:, None])

    def __call__(self, options):
        current = options[:, 0, 2]
        if self.last is not None:
            # Identify the executed command solely through the public record
            # made by the action wrapper. No hidden derivative at saturation.
            x = self.last
            measured = (current - x[:, 2]) / _DT
            keep = np.abs(current) < 1.0 - 1e-9
            if self.policy == "shuffled":
                measured = np.roll(measured, 1)
            if self.feedback:
                self.observe(x, measured, keep)
        w = 1 / (1 + np.exp(-np.clip(self.logodds, -60, 60)))
        self.history.append(w.copy())
        p = posterior(self.logp) @ self.W
        g = self.st.m[:, :, 0]
        if self.policy == "particles":
            w = np.ones_like(w)
        if self.policy in ("gauss", "scratch"):
            w = np.zeros_like(w)
        coeff = w[:, None] * p + (1 - w[:, None]) * g
        return (options @ coeff[:, :, None])[:, :, 0]

    def record(self, applied):
        self.last = applied[:, 0].copy()


def stress(seed, b=128):
    training = plant(seed + 859000, 256)
    W = regress(training[2], training[3][:, :, None])[:, :, 0]
    _, _, X, _, Q, _, _, host = plant(seed + 774100, b)
    a = choose(W, X, Q)
    r = np.arange(b)
    out = {}
    for kind in ("matched", "continuous", "rotation"):
        world = changed(host, kind, seed + 709900)
        y = _response(world.coeff, X)[0][r, a]
        out[kind] = {}
        for policy, feedback, k in [
            ("particles", False, 1),
            ("particles", True, 1),
            ("gauss", False, 1),
            ("gauss", True, 1),
            ("revise", False, 1),
            ("revise", True, 1),
            ("shuffled", True, 1),
            ("revise", True, 0),
            ("gauss", True, 0),
            ("scratch", True, 1),
            ("scratch", True, 0),
        ]:
            brain = Controller(W, b, policy, feedback)
            if k:
                brain.observe(X[r, a], y, np.ones(b, bool))
            cost = rollout(world, brain, record=brain.record)
            out[kind][f"{policy}_{int(feedback)}_{k}"] = dict(
                cost=cost.mean(), trust=np.mean(brain.history, 1)[[0, 1, 2, 4, 8, 17]].tolist()
            )
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1])
    start = time.process_time()
    r = stress(seed)
    print({k: round(v["cost"], 4) for k, v in r["rotation"].items()})
    r["cpu"] = time.process_time() - start
    with open(f"/tmp/revise-{seed}.json", "w") as f:
        json.dump(r, f, separators=(",", ":"))
