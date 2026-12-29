"""Practice generators. Regime and family labels never enter the network."""

import numpy as np
import torch

RELATIONS = np.array(["stable", "partial", "drift", "break", "unrelated", "reversed"])
FAMILIES = np.array(
    [
        "analog",
        "bilinear",
        "motor",
        "logic",
        "routing",
        "memory",
        "separable",
        "threshold",
        "radial",
        "actuator",
    ]
)


def practice(seed, b, narrow=False):
    r = np.random.default_rng(seed)
    f = r.integers(0, 2 if narrow else len(FAMILIES), b)
    g = r.integers(0, len(RELATIONS), b)
    x = r.uniform(-1, 1, (b, 48, 8))
    discrete = (f == 3) | (f == 4) | (f == 5)
    x[discrete] = np.sign(x[discrete])

    # Different task-specific gains, offsets, hidden coordinates and scales.
    def response(family):
        sparse = r.random((b, 8, 4)) < r.uniform(0.15, 1, (b, 1, 1))
        w = r.normal(size=sparse.shape) * (sparse + 0.03)
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        a, m, c, d = np.moveaxis((x @ w) * np.where(discrete, 1.0, 1.65)[:, None, None], -1, 0)
        u = np.take_along_axis(
            x, r.permuted(np.broadcast_to(np.arange(8), (b, 8)), axis=1)[:, None, :], 2
        )
        u *= r.choice([-1, 1], (b, 1, 8))
        # Effect of eight motor commands under nonlinear drag and unknown gains.
        gain = r.normal(0, 0.65, (b, 1, 8))
        velocity = np.zeros_like(a)
        for j in range(8):
            velocity = 0.89 * velocity + gain[:, :, j] * x[:, :, j] - 0.12 * np.tanh(velocity * 2)
        latch = np.zeros_like(a)
        for j in (0, 2, 4, 6):
            latch = np.where(u[:, :, j] > 0, u[:, :, j + 1], latch)
        h, i, j, k, l, _, _, _ = np.moveaxis(u, -1, 0)
        candidates = [
            np.tanh(1.6 * a) + 0.35 * m,
            0.67 * a * m + 0.5 * c,
            velocity,
            0.72 * h * i + 0.42 * j * k + 0.21 * l,
            np.where(h > 0, i, np.where(j > 0, k, l)),
            latch,
            0.65 * a + 0.38 * m + 0.18 * c + 0.13 * d,
            np.where(a > 0.15, 0.75 * m, 0.5 * c) + 0.24 * a,
            0.65 * (a**2 - 1.0) + 0.35 * m,
            np.tanh(1.4 * h - 0.65 * i + 0.75 * h * k) + 0.48 * j + 0.22 * c,
        ]
        out = np.stack(candidates, 1)[np.arange(b), family]
        return r.uniform(0.45, 1.25, (b, 1)) * out + r.normal(0, 0.32, (b, 1))

    shared = response(f)
    other = response(r.integers(0, len(FAMILIES) if not narrow else 2, b))
    related = response(f)
    z = shared.copy()
    z[g == 1] = (0.7 * shared + 0.64 * related)[g == 1]
    # Older archive rows gradually become less relevant. New task is stationary.
    phi = np.r_[np.linspace(1.65, 0.1, 16), np.zeros(32)]
    z[g == 2] = (np.cos(phi) * shared + np.sin(phi) * related)[g == 2]
    z[g == 3] = other[g == 3]
    z[g == 4] = related[g == 4]
    z[g == 5] = (-shared + 0.12 * other)[g == 5]
    y = np.concatenate((shared[:, :16], z[:, 16:]), 1)
    y[g == 2, :16] = z[g == 2, :16]
    y += r.uniform(0.01, 0.09, (b, 1)) * r.normal(size=y.shape)
    return x[:, :16], y[:, :16], x[:, 16:32], y[:, 16:32], x[:, 32:], y[:, 32:], RELATIONS[g]


def tensors(episode):
    return tuple(torch.as_tensor(a, dtype=torch.float32) for a in episode[:6])
