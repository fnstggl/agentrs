"""Stress the candidate explanation for the one-observation control result."""

import json, time
from dataclasses import replace
import numpy as np
from plant import plant, rollout, oracle, _response, do_nothing
from memory import regress
from skills import fit
from hybrid import information


def changed(world, kind, seed):
    coeff = world.coeff.copy()
    r = np.random.default_rng(seed)
    if kind == "continuous":
        coeff[:, :2] = r.uniform(-1.15, 1.15, (len(coeff), 2))
    if kind == "rotation":
        coeff[:, :2] = coeff[:, :2] @ np.array([[1, 1], [-1, 1]]) / np.sqrt(2)
    return replace(world, coeff=coeff)


def choose(W, X, Q):
    v = X @ W.T
    u = Q @ W.T
    weights = np.full((len(X), len(W)), 1 / len(W))
    return information(v, weights, u, 0.035).argmax(1)


def predict(W, x, y):
    score = -0.5 * (x @ W.T - y[:, None]) ** 2 / 0.035
    w = np.exp(score - score.max(1, keepdims=True))
    return (w / w.sum(1, keepdims=True)) @ W


def cost(world, M):
    return rollout(world, lambda x: (x @ M[:, :, None])[:, :, 0])


def sign_control(X, y):
    # Deliberately advantaged controller. We supply two actuator indices,
    # typical magnitudes, passive physics, and the fact each polarity is binary.
    W = np.tile([0.0, 0.0, -0.50, 0.29, 0.285, 0.21, 0.0, 0.0], (4, 1))
    W[:, :2] = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * 0.9
    mu = X @ W.T
    separation = np.diff(np.sort(mu, axis=2), axis=2).min(2)
    a = separation.argmax(1)
    r = np.arange(len(X))
    return predict(W, X[r, a], y[r, a])


def study(seed, b=128):
    train = plant(seed + 631000, 256)
    A = regress(train[2], train[3][:, :, None])[:, :, 0]
    _, _, X, _, Q, _, _, host = plant(seed + 681000, b)
    r = np.arange(b)
    tables = {}
    for n in (4, 16, 64, 256):
        W = A[:n]
        action = choose(W, X, Q)
        vact = (X @ W.T).var(-1).argmax(1)
        config = X[r, action]
        for kind in ("matched", "continuous", "rotation"):
            world = changed(host, kind, seed + 641000)
            y = _response(world.coeff, X)[0]
            z = y[r, action]

            def test(act):
                return cost(world, predict(W, X[r, act], y[r, act])).mean()

            row = tables.setdefault(kind, {})[n] = {}
            row["zero"] = cost(world, np.tile(W.mean(0), (b, 1))).mean()
            row["random"] = test(np.zeros(b, int))
            row["largest_variance"] = test(vact)
            row["active"] = test(action)
            row["shuffle"] = cost(world, predict(W, config, np.roll(z, 1))).mean()
            st = fit(W[:, :, None], "learned", seed).start(b, 0.012)
            st.update(config, z[:, None])
            row["gauss_same_probe"] = cost(world, st.m[:, :, 0]).mean()
            if n == 256:
                row["oracle"] = oracle(world).mean()
                row["idle"] = do_nothing(world).mean()
                row["sign"] = cost(world, sign_control(X, y)).mean()
                # Remove nonlinear product channels from both fit and deployment.
                linear = regress(train[2][:, :, :6], train[3][:, :, None])[:, :, 0]
                la = choose(linear, X[:, :, :6], Q[:, :, :6])
                coeff = predict(linear, X[r, la, :6], y[r, la])
                row["raw"] = cost(world, np.pad(coeff, [(0, 0), (0, 2)])).mean()
                # Same empirical moments, but sever the distinct modes.
                rng = np.random.default_rng(seed + 655000)
                g = rng.multivariate_normal(W.mean(0), np.cov(W.T), len(W))
                row["smoothed"] = cost(world, predict(g, config, z)).mean()
    return tables


if __name__ == "__main__":
    import sys

    s = int(sys.argv[1])
    start = time.process_time()
    table = study(s)
    print(s, table["matched"][256], flush=True)
    table["cpu"] = time.process_time() - start
    with open(f"/tmp/stress-{s}.json", "w") as f:
        json.dump(table, f, separators=(",", ":"))
