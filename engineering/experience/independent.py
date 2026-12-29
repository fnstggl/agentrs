"""Evaluation-only systems. Keep group labels outside the learner."""

import numpy as np

GROUPS = (
    "same_law",
    "shared_representation",
    "recoded",
    "composition",
    "partial",
    "misleading",
    "new_structure",
    "independent",
)
_N_LAWS = 5


def _frame(rng, observations):
    """Select five distinct sensors and their polarities once per system."""
    b = len(observations)
    axes = rng.random((b, 8)).argsort(axis=1)[:, None, :5]
    signs = rng.choice([-1.0, 1.0], size=(b, 1, 5))
    return signs * np.take_along_axis(observations, axes, axis=2)


def _law(z, kind, p):
    """Evaluate one calibrated three-sensor law per system."""
    u, v, w = np.moveaxis(z[..., :3], -1, 0)
    gate = 0.5 + 0.5 * np.tanh(2.2 * w + 1.1 * p)
    angle = 1.1 * w + 0.72 * p
    detuning = 2.4 * (w - 0.6 * p)
    # Fixed gains put responses on comparable scales without sample statistics.
    return np.choose(
        kind,
        (
            1.66 * (gate * u + (1 - gate) * v),
            1.47 * (u * np.cos(angle) + v * np.sin(angle)),
            1.06 * np.clip((u - (0.75 + 0.4 * p) * v) / (0.6 + 0.225 * w), -1, 1),
            1.94 * np.median([u, v + 0.65 * p, w - 0.65 * p], axis=0),
            2.16 * (u + v * detuning) / (1 + detuning**2),
        ),
    )


def _equilibrium(z, width):
    """Find the unique force balance of five saturating springs by bisection."""
    lo, hi = z.min(axis=-1), z.max(axis=-1)
    for _ in range(20):
        mid = (lo + hi) * 0.5
        force = np.tanh((z - mid[..., None]) / width[..., None]).sum(axis=-1)
        lo = np.where(force > 0, mid, lo)
        hi = np.where(force > 0, hi, mid)
    return 2.48 * (lo + hi) * 0.5


def independent(seed: int, b: int):
    """Return old_x, old_y, x, y, q, t and balanced evaluator-only labels.

    The learner may inspect old_x, old_y, x and q. Reveal y only at selected
    indices. Reserve t and the final labels exclusively for scoring.
    """
    rng = np.random.default_rng(seed)
    group = np.resize(rng.permutation(len(GROUPS)), b)
    rng.shuffle(group)
    obs = rng.uniform(-1, 1, (b, 48, 8)).astype(np.float32)
    sensors = _frame(rng, obs)
    kind = rng.integers(_N_LAWS, size=(b, 1))
    other = (kind + rng.integers(1, _N_LAWS, size=(b, 1))) % _N_LAWS
    p, fresh = rng.uniform(0.4, 1, (2, b, 1)) * rng.choice([-1, 1], (2, b, 1))

    history = _law(sensors, kind, p)
    old_y, prior = history[:, :16], history[:, 16:]
    z = sensors[:, 16:]
    target = np.empty_like(prior)

    # Recalibrate one parameter, or replace the rule on exactly the same inputs.
    i = group == 0
    target[i] = _law(z[i], kind[i], -p[i])
    i = group == 1
    target[i] = _law(z[i], other[i], fresh[i])

    # Rotate the sensor basis by 60 degrees about (1, 1, 1), keeping the rule.
    i = group == 2
    rotation = np.array([[2, -1, 2], [2, 2, -1], [-1, 2, 2]]) / 3
    target[i] = _law(z[i, :, :3] @ rotation.T, kind[i], p[i])

    # Use the historical response as an input to a different downstream rule.
    i = group == 3
    downstream = np.concatenate((prior[i, :, None] / 1.47, z[i, :, 3:]), axis=2)
    target[i] = _law(downstream, other[i], fresh[i])

    # Keep the leading sensor only, or invert the historical response exactly.
    i = group == 4
    target[i] = _law(z[i][:, :, [0, 3, 4]], kind[i], p[i])
    i = group == 5
    target[i] = -prior[i]

    # Replace the direct rule with an implicit five-sensor equilibrium.
    i = group == 6
    target[i] = _equilibrium(z[i], 0.25 + 0.125 * fresh[i])

    # Resample everything independently. Coincidental similarities are allowed.
    i = group == 7
    new_kind = rng.integers(_N_LAWS, size=(i.sum(), 1))
    target[i] = _law(_frame(rng, obs[i, 16:]), new_kind, fresh[i])

    old_x, x, q = np.split(obs, 3, axis=1)
    y, t = np.split(target, 2, axis=1)
    data = tuple(np.ascontiguousarray(a, dtype=np.float32) for a in (old_x, old_y, x, y, q, t))
    return (*data, np.asarray(GROUPS)[group])
