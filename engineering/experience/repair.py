"""A continually changing panel. Account for the attempts used to rebuild memories."""

import json
import numpy as np
from transfer import transfer


def discover(trace):
    # One fully measured panel. Discover disjoint categorical indicators and
    # create a candidate partition of buttons for each. This can be wrong.
    event = (trace.T @ trace == 0) | np.eye(trace.shape[1], dtype=bool)
    factors = np.unique(event, axis=0)
    if (factors.sum(0) != 1).any() or (trace @ factors.T != 1).any():
        raise ValueError("requires a complete, mutually exclusive indicator schema")
    partitions = tuple(trace[:, f].argmax(1) for f in factors)
    return factors, partitions


def plan(schema, tie, k):
    _, groups = schema
    N = len(tie)
    chosen = []
    for _ in range(k):
        novelty = sum((~np.isin(g, g[chosen])).astype(float) for g in groups)
        novelty[chosen] = -np.inf
        chosen.append(int((novelty + 1.0e-5 * tie).argmax()))
    return np.array(chosen)


def signature(bits, observed, factors):
    return np.concatenate([bits[:, f] @ observed[:, f].T for f in factors], axis=1)


def decode(schema, buttons, observed, goals, tie):
    factors, groups = schema
    parts = np.concatenate([g[:, None] == g[buttons] for g in groups], axis=1)
    target = signature(goals, observed, factors)
    distance = (parts != target[:, None, :]).sum(-1)
    distance[:, buttons] += parts.shape[1] + 1
    return (distance + tie * 1.0e-6).argmin(1)


def contradictions(schema, buttons, observed):
    factors, groups = schema
    matches = signature(observed, observed, factors)
    predicted = np.concatenate([v[buttons, None] == v[buttons] for v in groups], axis=1)
    return int((matches != predicted).sum())


def controller(seed, b=48, k=4, mode="library"):
    training, goals, a, c = transfer(seed + 102099, b)
    rng = np.random.default_rng(seed + 3369)
    count, n = a.shape
    # Preserve the old calibration, but the order, duration and existence of
    # changes and the true panel are all unavailable to the controller.
    phase = np.arange(count) // 12
    episodes = np.where((phase % 2 == 1)[:, None], c, a)
    lib = [discover(training[0])]
    rows = []
    for j, world in enumerate(episodes):
        # The first 4 tests are locked before seeing this session.
        buttons = plan(lib[0], rng.random(n), k)
        reading = goals[world[buttons]]
        proposed = decode(lib[0], buttons, reading, goals, rng.random((n, n)))
        # Score all possible new goals offline. Only ONE actual command and
        # the observed lights from that execution are returned for learning.
        fresh = np.setdiff1d(np.arange(n), world[buttons])
        success = (world[proposed[fresh]] == fresh).mean()
        # The actual requested goal is sampled independently of outcomes.
        # An already reached goal needs only its known button.
        demand = rng.integers(n)
        known = np.flatnonzero((reading == goals[demand]).all(1))
        act = buttons[known[0]] if len(known) else proposed[demand]
        attempted = np.unique(np.append(buttons, act))
        evidence = goals[world[attempted]]
        mismatch = [contradictions(s, attempted, evidence) for s in lib]
        extra = 0
        restored = 0
        if mismatch[0] and mode != "frozen":
            if min(mismatch) == 0 and mode == "library":
                lib.insert(0, lib.pop(int(np.argmin(mismatch))))
                restored = 1
            else:
                # Probe all *remaining* buttons. Decisions already scored are
                # final. No current performance credit for the extra calls.
                remaining = np.setdiff1d(np.arange(n), attempted)
                full = np.empty_like(goals)
                full[attempted] = evidence
                full[remaining] = goals[world[remaining]]
                lib.insert(0, discover(full))
                extra = len(remaining)
                if mode == "last":
                    lib = lib[:1]
        rows.append([success, extra, restored, int(world[act] == demand), len(lib)])
    return np.array(rows)


def summarize(seed):
    out = {}
    for mode in ("library", "last", "frozen", "frozen5"):
        r = (
            controller(seed, k=5, mode="frozen")
            if mode == "frozen5"
            else controller(seed, mode=mode)
        )
        out[mode] = dict(
            novel=r[:, 0].mean(),
            extra=int(r[:, 1].sum()),
            recalled=int(r[:, 2].sum()),
            live=r[:, 3].mean(),
            stored=int(r[-1, 4]),
            blocks=r[:, 0].reshape(4, 12).mean(1).tolist(),
        )
    return out


if __name__ == "__main__":
    allruns = [summarize(s) for s in range(81, 145)]
    for method in allruns[0]:
        for key in allruns[0][method]:
            print(method, key, np.mean([r[method][key] for r in allruns], 0))
    with open("/tmp/repair.json", "w") as f:
        json.dump(allruns, f, separators=(",", ":"))
