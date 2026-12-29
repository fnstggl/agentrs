"""Held-out control task. All quantities are dimensionless.

Two independently wired actuators heat or cool a chamber. The jacket exchanges
heat with the chamber and the outside air. Stored heat from earlier commands
keeps affecting the chamber after the actuators turn off. The supervised
target is chamber temperature *rate*, before the hard temperature limit.

Historical records, possible calibration experiments and held-out tests all
use independently prepared states. No rollout observations train the model.
Only the simulator and the privileged one-step comparator need the world.
"""

from dataclasses import dataclass

import numpy as np

_DT = 0.30
_ACTIONS = np.array([(u, v) for u in (-1.0, 0.0, 1.0) for v in (-1.0, 0.0, 1.0)])
_ENERGY = 0.012 * np.sum(_ACTIONS**2, axis=1)
_STEPS_PER_GOAL = 6


@dataclass(frozen=True)
class _World:
    coeff: np.ndarray
    initial: np.ndarray
    ambient: np.ndarray
    goals: np.ndarray


def _features(u, v, chamber, jacket, stored, ambient):
    """Observable commands, sensors and two command-by-temperature products."""
    return np.stack(
        np.broadcast_arrays(u, v, chamber, jacket, stored, ambient, u * jacket, v * chamber),
        axis=-1,
    )


def _response(coeff, features):
    """Return the temperature rate and instantaneous actuator heat flux."""
    a, b, aj, bc, exchange, leak, lag = coeff.T[:, :, None]
    u, v, chamber, jacket, stored, ambient, uj, vc = features.transpose(2, 0, 1)
    flux = a * (u + aj * uj) + b * (v + bc * vc)
    rate = (
        flux
        + exchange * (jacket - chamber)
        + leak * (ambient - chamber)
        + lag * stored
        - 0.08 * chamber**3
    )
    return rate, flux


def plant(seed: int, b: int):
    """Return old_x, old_y, x, y, q, t, groups, world for b independent plants.

    Each bank contains 16 transitions. The group indicates how many actuator
    polarities changed since the historical record. Only the evaluator sees
    that group. Gains, sensor dependence and passive physics are shared over
    time within a plant. Scaling is fixed, with no statistics from test data.
    """
    rng = np.random.default_rng(seed)
    coeff = rng.uniform(
        [0.65, 0.65, -0.40, -0.40, 0.16, 0.12, 0.18],
        [1.15, 1.15, 0.40, 0.40, 0.42, 0.30, 0.39],
        (b, 7),
    )
    coeff[:, :2] *= rng.choice([-1, 1], (b, 2))
    changed = rng.integers(3, size=b)
    groups = np.array(["stable", "partial", "reversal"])[changed]
    history = coeff.copy()
    history[changed == 2, :2] *= -1
    one = np.flatnonzero(changed == 1)
    history[one, rng.integers(2, size=len(one))] *= -1

    def bank(parameters):
        inputs = _features(*rng.uniform(-1, 1, (6, b, 16)))
        rates, _ = _response(parameters, inputs)
        return inputs, rates

    old_x, old_y = bank(history)
    x, y = bank(coeff)
    q, t = bank(coeff)
    initial = rng.uniform(-0.45, 0.45, (b, 3))
    sign = rng.choice([-1, 1], (b, 1))
    levels = sign * [1, -1, 1] * rng.uniform(0.40, 0.80, (b, 3))
    goals = np.repeat(levels, _STEPS_PER_GOAL, axis=1)
    phase = rng.uniform(0, 2 * np.pi, (b, 1))
    ambient = 0.70 * np.sin(phase + 0.34 * np.arange(goals.shape[1])) + rng.uniform(
        -0.20, 0.20, goals.shape
    )
    return old_x, old_y, x, y, q, t, groups, _World(coeff, initial, ambient, goals)


def rollout(world, predict, record=None):
    """Mean squared tracking error plus command energy, per world. Lower wins.

    A frozen predict(features[b, 9, 8]) -> rates[b, 9] sees only the current
    sensors and each possible command. Choose the action minimizing estimated
    one-step cost. Then apply just that action to the true coupled system.
    Each call replays the same initial state, setpoints and ambient forcing.
    """
    chamber, jacket, stored = world.initial.T
    cost = np.zeros(len(chamber))
    for outside, goal in zip(world.ambient.T, world.goals.T):
        sensors = (chamber[:, None], jacket[:, None], stored[:, None], outside[:, None])
        options = _features(*_ACTIONS.T, *sensors)
        pred = np.asarray(predict(options), dtype=float)
        if pred.shape != options.shape[:2] or not np.isfinite(pred).all():
            raise ValueError("predict must return one finite rate per plant and action")
        estimate = np.clip(chamber[:, None] + _DT * pred, -1, 1)
        choice = np.argmin((estimate - goal[:, None]) ** 2 + _ENERGY, axis=1)

        applied = _features(*_ACTIONS[choice].T[:, :, None], *sensors)
        if record is not None:
            record(applied.copy())
        rate, flux = _response(world.coeff, applied)
        jacket = 0.72 * jacket + 0.19 * chamber + 0.09 * outside
        stored = 0.42 * stored + 0.58 * np.tanh(flux[:, 0])
        chamber = np.clip(chamber + _DT * rate[:, 0], -1, 1)
        cost += (chamber - goal) ** 2 + _ENERGY[choice]
    return cost / world.goals.shape[1]


def do_nothing(world):
    """All predicted effects equal, so zero command uniquely minimizes energy."""
    return rollout(world, lambda options: np.zeros(options.shape[:2]))


def oracle(world):
    """Exact dynamics for greedy action selection. This is no long-run bound."""
    return rollout(world, lambda options: _response(world.coeff, options)[0])
