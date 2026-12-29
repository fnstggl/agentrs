"""Held-out intervention task. A pulse passes through a four-channel relay.

Each action selects a source (four one-hot coordinates) and sets four switches
(-1 or +1). Each switch, when active, exchanges one pair of channels. The
affected pairs, their order, active polarities and output names are unknown.
The pulse starts afresh on every intervention. Shared routes create local
regularities, but two switches sharing a channel need not commute.

The host presents eight switch settings in all four source configurations,
shuffled. Every setting routes to all four exits, so each label appears eight
times. Independently permuting the output codes in each task makes each
individual label uniform before feedback. This does not imply independence
between labels within a task. The task is finite and deterministic once drawn.

Only the host may call make. The optional evaluate wrapper gives the policy
descriptors, observed replies and a legal action mask. A blind evaluation
requires freezing the learner before drawing the seed, never training on this
generator and not using scores to choose checkpoints. This is an interface,
not a sandbox against code with access to host memory or seeds.
"""
import numpy as np


_PAIRS = np.array([(i, j) for i in range(4) for j in range(i)])
_SETTINGS = (2 * ((np.arange(16)[:, None] >> np.arange(4)) & 1) - 1).astype(np.float32)


def _route(source, switches, pairs, order, polarity, names):
    terminal = source.copy()
    for control in order:
        a, b = pairs[control]
        active = switches[:, control] == polarity[control]
        terminal = np.where(active & (terminal == a), b,
                            np.where(active & (terminal == b), a, terminal))
    return names[terminal]


def make(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return host arrays X[n,32,8] float32 and Y[n,32] int64.

    Numbering tasks independently makes prefixes stable across batch sizes.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    X = np.empty((n, 32, 8), dtype=np.float32)
    Y = np.empty((n, 32), dtype=np.int64)
    basis = np.eye(4, dtype=np.float32)
    for i, stream in enumerate(np.random.SeedSequence(seed).spawn(n)):
        design, machine, code = map(np.random.default_rng, stream.spawn(3))
        # Draw controls independently of the machine. Every bit must vary.
        while True:
            panel = _SETTINGS[design.permutation(16)[:8]]
            if np.all(np.ptp(panel, axis=0) > 0):
                break
        serial = design.permutation(32)
        source, switches = serial % 4, panel[serial // 4]
        X[i, :, :4], X[i, :, 4:] = basis[source], switches
        pairs = _PAIRS[machine.permutation(6)[:4]]
        Y[i] = _route(source, switches, pairs, machine.permutation(4),
                      machine.choice([-1, 1], size=4), code.permutation(4))
    return X, Y


def evaluate(policy, seed: int, n: int, budget: int = 8, holdout: int = 0):
    """Predict before probing, then reveal one response per task per step.

    policy(X, observed, available) returns (probabilities[n,32,4], indices[n]).
    Observed labels begin at -1. On the terminal call available is all False
    and indices can be None. Returned metrics are arrays [budget+1,n] per
    independent task. choices has shape [budget,n]. When comparing policies,
    reserve e.g. holdout=8 actions to score the same questions at every step.
    The default scores every unseen action, whose difficulty can vary by policy.
    """
    if not isinstance(budget, (int, np.integer)) or not 1 <= budget <= 8:
        raise ValueError("budget must be an integer from 1 to 8")
    if not isinstance(holdout, (int, np.integer)) or not 0 <= holdout <= 32 - budget:
        raise ValueError("invalid holdout size")
    X, truth = make(seed, n)
    observed = np.full_like(truth, -1)
    fixed = np.zeros_like(truth, dtype=bool)
    task = np.arange(n)
    if holdout:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2**32-1,)))
        rows = rng.random((n, 32)).argsort(axis=1)[:, :holdout]
        fixed[task[:, None], rows] = True
    result = {"choices": np.empty((budget, n), dtype=np.int64)}
    for step in range(budget + 1):
        unseen = observed < 0
        legal = unseen & ~fixed & (step < budget)
        p, index = policy(X.copy(), observed.copy(), legal.copy())
        p = np.asarray(p, dtype=np.float64)
        if (p.shape != (n, 32, 4) or not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(-1), 1, rtol=0, atol=1e-5)):
            raise ValueError("expected normalized finite class probabilities")
        p = p / p.sum(axis=-1, keepdims=True)
        pt = np.take_along_axis(p, truth[..., None], -1)[..., 0]
        for metric, scores in (("nll", -np.log(pt.clip(min=1e-12))),
                               ("accuracy", (p.argmax(-1) == truth)),
                               ("brier", (p*p).sum(-1) + 1 - 2*pt)):
            for prefix, mask in (("", unseen), ("fixed_", fixed)):
                if prefix and not holdout:
                    continue
                if step == 0:
                    result[prefix + metric] = np.empty((budget+1, n))
                result[prefix + metric][step] = (scores * mask).sum(1) / mask.sum(1)
        if step == budget:
            break
        index = np.asarray(index)
        if (index.shape != (n,) or index.dtype.kind not in "iu" or
                (index < 0).any() or (index >= 32).any() or not legal[task, index].all()):
            raise ValueError("invalid, repeated or reserved intervention")
        result["choices"][step] = index
        observed[task, index] = truth[task, index]
    return result
