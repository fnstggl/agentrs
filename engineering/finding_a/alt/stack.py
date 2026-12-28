"""One-pass meta-regression with support-dependent kernel weights.

Run OPENBLAS_NUM_THREADS=1 python3 -B finding_a/alt/stack.py from engineering/.
No gradient steps, early stopping, practice replay or adaptation on recipient
queries. Use the same observations, standardization and practice stream as
science.train. Only the meta-regression coefficients transfer at deployment.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

if __package__ and __package__.startswith("engineering."):
    from ... import science as sci
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import science as sci


COUNTS = (0, 32, 128, 512, 2048)
PREFIXES = (8, 16, 32)
FAMILIES = ("switch", "wave")
ARMS = ("ridge", "mixed", "bayes", "global", "gated")


def design(x, prior, ids, observed):
    """Compute predictions and a gate using only the observed residuals.

    All kernels are positive semidefinite on standardized covariates. The bank
    spans linear, polynomial and stationary models at different shrinkages,
    plus a no-signal model. The final expert averages over the bank conditional
    on support labels, integrating an unknown scale with an InvGamma(1,1)
    prior. Each expert has equal prior probability.
    """
    ids = np.asarray(ids, dtype=int)
    n, d = len(ids), x.shape[1]
    dy = np.asarray(observed) - prior[ids]
    base = sci.update(None, x, prior, ids, observed)[0]
    a = x[ids]
    dot = x @ a.T / d
    norm = (x*x).mean(axis=1)
    dist = np.maximum(norm[:, None] + norm[ids] - 2*dot, 0.)
    rbf = np.exp(-0.5*dist)
    poly = dot*dot
    mixed = 0.5*dot + 0.25*poly + 0.25*rbf
    kernels = np.stack([
        np.zeros_like(dot), dot, dot, 0.5*dot + 0.5*poly, poly,
        np.exp(-0.125*dist), rbf, np.exp(-2.*dist), mixed
    ])
    noise = np.array([1., 0.05, 1., 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    kernels[1:] += 0.05  # modest Gaussian prior on a constant offset
    gram = kernels[:, ids, :] + np.eye(n)*noise[:, None, None]
    chol = np.linalg.cholesky(gram)
    rhs = np.broadcast_to(dy[:, None], (len(gram), n, 1))
    z = np.linalg.solve(chol, rhs)
    alpha = np.linalg.solve(chol.transpose(0, 2, 1), z)
    preds = (kernels @ alpha)[:, :, 0].T
    half_logdet = np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    evidence = -half_logdet - (1 + n/2)*np.log1p(0.5*(z*z).sum(axis=(1, 2)))
    weights = np.exp(evidence - evidence.max())
    avg = preds @ (weights/weights.sum())
    experts = np.column_stack([preds, avg]) + prior[:, None]
    rms = float(np.sqrt(np.mean(dy*dy) + 1e-12))
    gate = np.r_[1., np.tanh((evidence[1:] - evidence[0])/np.sqrt(n)),
                 np.tanh(np.log(n/(2*d))), np.tanh(np.log(rms)),
                 abs(dy.mean())/rms, np.tanh(np.mean((dy/rms)**4)/3. - 1.)]
    return base, experts, gate


def regress(gram, cross):
    """Regularization in units of task-averaged normalized query error.

    Penalize the sum of squared coefficient changes from the unchanged
    ridge predictor. Scale precision with parameter count so an expanded
    feature bank does not automatically get a broader aggregate prior.
    """
    p = len(cross)
    return np.linalg.solve(gram + (p/10.)*np.eye(p), cross)


def checkpoints(seed, counts=COUNTS):
    """Yield (practice count, {'gated': W, 'global': w}, labels consumed).

    A single stream builds constant-size sufficient statistics. No data
    from previous tasks is required to continue training.
    """
    counts = tuple(counts)
    if not counts or any(c < 0 for c in counts) or list(counts) != sorted(set(counts)):
        raise ValueError("checkpoints must be increasing distinct nonnegative counts")
    rng = np.random.default_rng(seed)
    labels = 0
    if 0 in counts:
        yield 0, {"gated": None, "global": None}, labels
    for i in range(max(counts)):
        x, y = sci.world(seed*100000 + i, sci.PRACTICE[i % len(sci.PRACTICE)])
        n = int(rng.integers(8, 32))
        perm = rng.permutation(len(x))
        ids, q = perm[:n], perm[n:n+24]
        obs = y[ids]
        labels += n + len(q)
        base, experts, gate = design(sci.standardize(x), np.zeros(len(x)), ids, obs)
        diff = experts[q] - base[q, None]
        k = diff.shape[1]
        phi = (gate[None, :, None] * diff[:, None, :]).reshape(len(q), -1)
        # One normalized loss per practice task, bounded near zero energy.
        weight = 1/(len(q)*max(np.mean(obs*obs), 0.25**2))
        if i == 0:
            gram = np.zeros((phi.shape[1], phi.shape[1]))
            cross = np.zeros(phi.shape[1])
        gram += weight * (phi.T @ phi)
        cross += weight * (phi.T @ (y[q] - base[q]))
        if i + 1 in counts:
            params = {"gated": regress(gram, cross).reshape(-1, k),
                      "global": regress(gram[:k, :k], cross[:k])[None, :]}
            yield i + 1, params, labels


def train(seed, count):
    _, params, labels = next(checkpoints(seed, (count,)))
    return params, labels


def predict(params, x, prior, ids, observed, arm="gated"):
    """Predict all rows, given standardized x, prior and only observed labels."""
    if arm not in ARMS:
        raise ValueError(arm)
    if not len(ids):
        return prior.copy()
    return combine(params, *design(x, prior, ids, observed), arm)


def combine(params, base, experts, gate, arm):
    """Reuse a design across nested checkpoints for retrospective scoring."""
    if arm == "ridge":
        return base
    if arm == "mixed":
        return experts[:, -2]
    if arm == "bayes":
        return experts[:, -1]
    if arm not in ("global", "gated"):
        raise ValueError(arm)
    w = params[arm]
    if w is None:
        return base
    return base + (experts - base[:, None]) @ (gate[:len(w)] @ w)


def panel(seeds=(301, 302, 303), start=410000000, cases=128, families=FAMILIES):
    """Return family x recipient x seed x count x arm x prefix MSE."""
    t0 = time.perf_counter()
    fits = [list(checkpoints(s)) for s in seeds]
    fit_seconds = time.perf_counter() - t0
    errors = np.empty(tuple(map(len, (families, range(cases), seeds, COUNTS, ARMS, PREFIXES))))
    for f, family in enumerate(families):
        for j in range(cases):
            raw, y = sci.world(start + 10000*f + j, family)
            x = sci.standardize(raw)
            for t, n in enumerate(PREFIXES):
                args = design(x, np.zeros(len(x)), np.arange(n), y[:n])
                for s, fit in enumerate(fits):
                    for c, (_, params, _) in enumerate(fit):
                        for a, arm in enumerate(ARMS):
                            pred = combine(params, *args, arm)
                            errors[f, j, s, c, a, t] = np.mean((y[-16:] - pred[-16:])**2)
    return errors, [[labels for _, _, labels in fit] for fit in fits], fit_seconds


def summary(seeds=(301, 302, 303), start=410000000, cases=128):
    """Compact means and paired differences, conditional on training seeds."""
    t0 = time.perf_counter()
    errors, labels, fit = panel(seeds, start, cases)
    data = dict(seeds=seeds, start=start, cases=cases, counts=COUNTS, prefixes=PREFIXES,
                arms=ARMS, labels=labels, fit_seconds=fit, total_seconds=time.perf_counter()-t0)
    for family, values in zip(FAMILIES, errors):
        record = data[family] = {}
        for a, arm in enumerate(ARMS):
            means = values[:, :, :, a].mean(axis=(0, 1))
            if arm not in ("global", "gated"):
                means = means[0]  # fixed controls are identical across checkpoints
            record[arm] = means.round(7).tolist()
        for i, count in enumerate(COUNTS[:-1]):
            delta = values[:, :, i, -1] - values[:, :, -1, -1]
            two_se = 2*delta.mean(axis=1).std(axis=0, ddof=1)/np.sqrt(cases)
            record[f"gated_{count}_minus_{COUNTS[-1]}"] = dict(
                seeds=delta.mean(axis=0).round(7).tolist(),
                mean=delta.mean(axis=(0, 1)).round(7).tolist(),
                two_se=two_se.round(7).tolist())
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summary()
    if args.output is not None:
        with args.output.open("x") as out:
            json.dump(report, out, allow_nan=False, indent=2)
            out.write("\n")
    print("fit", report["fit_seconds"], "total", report["total_seconds"])
    for family in FAMILIES:
        print(family, PREFIXES)
        for arm in ARMS:
            print(arm, np.asarray(report[family][arm]).round(5))
