"""Learn which source measurements aid a later investigation. Synthetic development only.

Host observes all counterfactuals during training. At deployment the chooser gets
only source settings, the bought source values, and its own learned weights.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import investigate as host
import numpy as np
import science as sci

N = 48
ARMS = ("active", "blind", "crossed", "spread", "uniform", "prefix", "none")


def pair(seed, family):
    x, y = sci.world(seed, family)
    # Independent settings of the same underlying response. The second instrument
    # has a modest change of units. A second world with opposite sign tests harm.
    return (x - x[:N].mean(0)) / np.maximum(x[:N].std(0), 1e-6), y


def future(x, y, sign=1):
    # Host only. First eight target responses calibrate the predictor.
    return np.r_[y[:N], 0.25 + sign*1.25*y[N:]]


def loss(x, labels, history):
    """Same diagnostic reader with and without memory. No policy sees these errors."""
    ids = [*history, *range(N, N+8)]
    mu, _ = sci.update(None, x, np.zeros(len(x)), ids, labels[ids])
    return np.mean((mu[N+8:]-labels[N+8:])**2)


def fields(x, ids, bought, blind):
    # The same features, masks and capacity for a separately trained blind policy.
    # Remove all source outcomes from that policy.
    seen = np.zeros(len(ids)) if blind else np.asarray(bought)
    center = seen - seen.mean()
    z = x[ids]
    inv = np.linalg.inv(z.T @ z + 2*np.eye(z.shape[1]))
    h = x @ inv @ z.T
    dot = x @ z.T / z.shape[1]
    scale = max(seen.std(), 1e-4)
    return np.column_stack((np.ones(len(x)), (x*x).mean(1),
                            np.sqrt(np.maximum(0, ((x @ inv)*x).sum(1))),
                            dot.max(1), dot.min(1), (dot*dot).mean(1),
                            (h*h).sum(1), np.abs(h @ center)/scale,
                            (dot @ center)/(scale*len(ids)), h @ (center/scale),
                            (dot**2 @ center)/(scale*len(ids))))


def fit(seed, count):
    """Supervise a nonlinear ranker using measured marginal effects on B.
    All candidate trials count, including losers. No B is reused at evaluation.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.45, (11, 32))
    xs = [[], []]
    targets, forks, used = [], 0, 0
    for j in range(count):
        x, y = pair(200000000+seed*10000+j, sci.PRACTICE[j % 3])
        labels = future(x, y)
        k = int(rng.integers(8, 16))
        ids = list(range(k))
        # Counterfactual candidates are individually refitted, never pooled.
        candidates = rng.choice(np.arange(k, N), 8, replace=False)
        before = loss(x, labels, ids)
        gains = np.array([before-loss(x, labels, ids+[i]) for i in candidates])
        targets.append((gains-gains.mean()) / max(gains.std(), 1e-5))
        for blind in (0, 1):
            f = fields(x[:N], ids, y[ids], blind)[candidates]
            phi = np.tanh(f @ w)
            xs[blind].append(phi-phi.mean(0))
        forks += len(candidates)
        used += k + len(candidates) + 32
    yy = np.concatenate(targets)
    def head(rows):
        z = np.concatenate(rows)
        return np.linalg.solve(z.T@z + np.eye(z.shape[1]), z.T@yy)
    return (w, head(xs[0]), head(xs[1])), dict(candidate_fits=forks, baseline_fits=count,
                                            labels_used=used,
                                            generated_responses=count*80)


def decide(params, x, ids, outcomes, arm):
    if arm == "uniform":
        return len(ids)
    if arm == "crossed":
        outcomes = outcomes[::-1]
    w, active, blind = params
    f = fields(x, ids, outcomes, arm in ("blind", "spread"))
    scores = f[:, 2].copy() if arm == "spread" else np.tanh(f @ w) @ (blind if arm == "blind" else active)
    scores[ids] = -np.inf
    return int(scores.argmax())


def episode(params, seed, family):
    x, y = pair(seed, family)
    row = {}
    for arm in ARMS:
        ids = [] if arm == "none" else list(range(8))
        if arm not in ("none", "prefix"):
            for _ in range(8):
                # x[:N] is standardized using only source statistics by pair().
                pick = decide(params, x[:N], ids, y[ids], arm)
                if pick in ids or not 0 <= pick < N:
                    raise ValueError("invalid action")
                ids.append(pick)
        row[arm] = [float(loss(x, future(x, y, sign), ids)) for sign in (1, -1)]
        row[arm].append(ids[8:])
    return row


def run():
    start = perf_counter_ns()
    groups = []
    for seed in (421, 422, 423, 424):
        params, cost = fit(seed, 512)
        group = dict(seed=seed, cost=cost, rules=host.digest([v.tolist() for v in params]))
        for k, family in enumerate(sci.TRANSFER):
            group[family] = [episode(params, 700000000+k*10000+i, family) for i in range(64)]
        groups.append(group)
    return dict(groups=groups, wall_ns=perf_counter_ns()-start)


def summary(data):
    for family in sci.TRANSFER:
        for arm in ARMS:
            scores = np.array([[r[arm][:2] for r in g[family]] for g in data["groups"]])
            print(family, arm, scores.mean((0, 1)).round(5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    summary(result)
