"""Microscope preset transfer with a mechanical change on one optical path.

Each of 42 buttons selects a sample bay, a filter and a camera. Twelve binary
readouts report the selected sample, filter and camera, one active bit per
component. The instrument can be reloaded and recabled between sessions.
Inside a session the mapping is deterministic and every pattern is reachable
exactly once. This tests compositional reassignment, not arbitrary rewiring.
"""

import numpy as np

_SIZES = (7, 3, 2)


def transfer(seed: int, b: int):
    """Return two practice panels, the goal table and two paired test banks.

    practice[2, 42, 12] and goals[42, 12] contain only binary sensor readings.
    ids1[b, 42] and ids2[b, 42] are evaluator keys. For attempted button a
    in panel i reveal only goals[ids[i, a]]. Do not supply an integer ID.
    Both banks use identical reloads. The second has a one-bay offset on
    the second camera path. Its effect depends on two controls jointly.
    """
    rng = np.random.default_rng(seed)
    n = int(np.prod(_SIZES))
    codes = np.unravel_index(np.arange(n), _SIZES)
    patterns = np.concatenate([np.eye(w)[c] for w, c in zip(_SIZES, codes)], axis=1)
    # The ordering of buttons, goal rows and sensor wires carries no key.
    buttons = rng.permutation(n)
    goal_order = rng.permutation(n)
    goals = patterns[goal_order][:, rng.permutation(patterns.shape[1])]
    goal_id = np.argsort(goal_order)
    bay, color, camera = np.unravel_index(buttons, _SIZES)

    def reloads(count):
        labels = []
        for width, control in zip(_SIZES, (bay, color, camera)):
            slots = np.tile(np.arange(width), (count, 1))
            labels.append(rng.permuted(slots, axis=1)[:, control])
        return goal_id[np.ravel_multi_index(tuple(labels), _SIZES)]

    def repeats_practice(panels):
        repeat = np.zeros(len(panels), dtype=bool)
        for j in range(2):
            repeat[j + 1 :] |= (panels[j + 1 :] == panels[j]).all(axis=1)
        return repeat

    panels = reloads(b + 2)
    repeated = repeats_practice(panels)
    while repeated.any():
        panels[repeated] = reloads(repeated.sum())
        repeated = repeats_practice(panels)
    practice = goals[panels[:2]]
    ids1 = panels[2:].copy()
    shifted = np.ravel_multi_index(((bay + camera) % _SIZES[0], color, camera), _SIZES)
    # A practice panel always gives the same sample on both paths for the
    # same bay. The shifted panel never does, so no practice map can recur.
    ids2 = ids1[:, np.argsort(buttons)[shifted]]
    return practice, goals, ids1, ids2


def factor_baseline(training, goals, ids, k, seed):
    """Return per-panel unseen accuracy using an inferred factorization.

    Greedily probe buttons covering previously unseen practice indicators.
    For each desired goal, compare its overlap with the observed probes in
    each sensor group to the corresponding pattern on the practice panel.
    With independent relabeling a perfect match always exists. This rule can
    fail when a component depends on multiple controls. No shift flag or
    physical slot order is used. Score uniform ties in expectation.
    """
    n, d = goals.shape
    if not 0 <= k < n:
        raise ValueError("at least one untried button is required")
    if k == 0:
        return np.full(len(ids), 1 / n)
    rng = np.random.default_rng(seed)
    records = training.reshape(-1, d)
    # Mutually exclusive indicators form a component in a complete factorial
    # panel. No component labels, cardinalities or sensor ranges are supplied.
    exclusive = (records.T @ records == 0) | np.eye(d, dtype=bool)
    components = np.unique(exclusive, axis=0)
    old = training[0]
    available = np.ones(n, dtype=bool)
    uncovered = np.ones(d, dtype=bool)
    probes = []
    for _ in range(k):
        gain = old @ uncovered
        gain[~available] = -1
        button = rng.choice(np.flatnonzero(gain == gain.max()))
        probes.append(button)
        available[button] = False
        uncovered &= old[button] == 0

    def signature(patterns, observed):
        overlaps = [patterns[:, c] @ observed[..., c].swapaxes(-1, -2) for c in components]
        return (2 * np.concatenate(overlaps, axis=-1) - 1).astype(np.float32)

    templates = signature(old[available], old[probes])
    accuracy = np.empty(len(ids))
    for start in range(0, len(ids), 256):
        batch = ids[start : start + 256]
        seen = goals[batch[:, probes]]
        targets = signature(goals, seen)
        scores = templates @ targets.swapaxes(-1, -2)
        best = scores == scores.max(axis=1, keepdims=True)
        probability = best / best.sum(axis=1, keepdims=True)
        # Only evaluation needs the hidden outcomes of the untried buttons.
        credit = np.take_along_axis(probability, batch[:, available, None], axis=2)
        accuracy[start : start + len(batch)] = credit.mean(axis=(1, 2))
    return accuracy
