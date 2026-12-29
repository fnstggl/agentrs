"""Online memory of how consequences co-vary. Same update for sensors and symbols.

An episode has a matrix of effects W. Performing x reveals x W plus noise.
For opaque interventions, x is simply a row of the identity matrix.
The learner never needs the meaning of an intervention or the task class.
"""

import numpy as np


def tr(a):
    return a.swapaxes(-2, -1)


def regress(X, Y, ridge=0.025):
    """Reconstruct past effects from public experience, not simulator parameters."""
    return np.linalg.solve(tr(X) @ X + ridge * np.eye(X.shape[-1]), tr(X) @ Y)


class Memory:
    def __init__(self, width, dim):
        self.n = 0
        self.mean = np.zeros((width, dim))
        self.scatter = np.zeros((width, width))

    def consolidate(self, effects):
        self.n += 1
        delta = effects - self.mean
        self.mean += delta / self.n
        self.scatter += delta @ (effects - self.mean).T / effects.shape[-1]

    def prior(self, mode="learned"):
        p, d = self.mean.shape
        cov = self.scatter / max(1, self.n - 1)
        scale = max(np.trace(cov) / p, 0.001)
        shrink = 1 / (1 + self.n / 4)
        cov = (1 - shrink) * cov + shrink * scale * np.eye(p)
        if mode == "diagonal":
            cov = np.diag(cov.diagonal())
        return self.mean.copy(), cov

    def start(self, b, noise, mode="learned"):
        mu, C = self.prior(mode)
        return State(np.repeat(mu[None], b, 0), np.repeat(C[None], b, 0), noise)


class State:
    def __init__(self, m, C, noise):
        self.m, self.C, self.noise = m, C, noise

    def predict(self, x):
        return x @ self.m

    def gain(self, x, Q):
        cross = x @ self.C
        obs_var = (cross * x).sum(-1).clip(0) + self.noise
        return (cross @ tr(Q)) ** 2 / obs_var[:, :, None]

    def update(self, x, y):
        # Vectorized independent sessions, each with one new vector-valued observation.
        v = self.C @ x[:, :, None]
        d = (tr(v) @ x[:, :, None]).clip(0) + self.noise
        residual = y[:, None] - x[:, None] @ self.m
        self.m += (v / d) @ residual
        self.C -= (v / d) @ tr(v)

    def decide(self, x, Q, policy):
        if policy == "variance":
            return self.gain(x, Q).mean(-1)
        if policy == "decision":
            # Expected value of information for maximizing a scalar reward.
            # Common Gauss-Hermite nodes, with signed posterior mean shifts.
            a, w = np.polynomial.hermite.hermgauss(13)
            v = x @ self.C
            shift = v @ tr(Q) / np.sqrt(self.noise + (v * x).sum(-1, keepdims=True).clip(0))
            mu = tr(self.predict(Q))
            futures = mu[..., None] + shift[..., None] * (np.sqrt(2) * a)
            return (futures.max(2) @ w) / np.sqrt(np.pi) - mu.max(2)
        raise ValueError(policy)
