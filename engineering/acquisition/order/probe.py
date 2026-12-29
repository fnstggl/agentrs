"""Independent NumPy diagnostic. No imports from the GPU worker. Run with -B."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

PREFIXES = (8, 32, 128, 512, 2048)
ARMS = ("kernel", "content", "random", "address", "offset")
# Log gamma tables for Dirichlet-multinomial evidence.
GAMMA = {a: np.array([math.lgamma(i+a) - math.lgamma(a) for i in range(2049)])
         for a in (0.25, 0.50, 0.75, 1.00)}


def world(seed, independent=False):
    """Like the repaired public development family, different random generator."""
    r = np.random.default_rng(seed)
    places, d, c, style = map(int, r.integers([3, 1, 2, 0], [9, 5, 5, 4]))
    eps = float(r.choice([0., .05, .1]))
    selectors = r.normal(size=(4, 2))
    x = r.normal(size=(512 + 2048 + 256, 8, 4))
    if style == 1:
        x = .1*x + 2*np.eye(4)[r.integers(4, size=x.shape[:2])] - .5
    elif style == 2:
        x[:, 1:] = .6*x[:, 1:] + .8*x[:, :-1]
    elif style == 3:
        x *= np.exp(r.normal(0, .5, x.shape[:2]))[:, :, None]
    x[:, places:] = 0.
    x[:, :, d:] = 0.
    i, j = np.argmax(x @ selectors, axis=1).T
    if independent:
        # Same selectors, new randomly chosen mapping from address pairs to scores.
        score = r.permutation(64).reshape(8, 8)[i, j]
    else:
        score = i-j
    values, counts = np.unique(score[:512], return_counts=True)
    boundaries = counts.cumsum()[:-1]
    breaks = []
    for t in range(1, c):
        feasible = np.where(boundaries > (breaks[-1][0] if breaks else 0))[0]
        if len(feasible):
            best = feasible[np.argmin(abs(boundaries[feasible] - 512*t/c))]
            breaks.append((boundaries[best], values[best]+values[best+1]))
    k = len(breaks)+1
    y = r.permutation(k)[np.searchsorted([mid for _, mid in breaks], 2*score)]
    y = np.where(r.random(len(y)) < eps, r.integers(k, size=len(y)), y)
    return (x[512:2560].astype('f'), y[512:2560],
            x[2560:].astype('f'), y[2560:], k,
            dict(style=style, places=places, channels=d, noise=eps, classes=k))


def softmax(t, axis=-1):
    z = np.exp(t - t.max(axis=axis, keepdims=True))
    return z/z.sum(axis=axis, keepdims=True)


def kernel(x, y, q, k):
    """Conventional control. Model-average scales by support LOO log score."""
    a, b = x.reshape(len(x), -1).astype(float), q.reshape(len(q), -1).astype(float)
    mu, scale = a.mean(0), a.std(0)
    norm = np.sqrt(np.sum(scale > 0)) * np.maximum(scale, 1.e-6)
    a, b = (a-mu)/norm, (b-mu)/norm
    v = np.vstack([a, b])
    lin = v@a.T
    sq = (v*v).sum(1)
    rbf = np.exp(lin - .5*sq[:, None] - .5*sq[:len(a)])
    K = .5*(rbf+lin)
    labels = np.eye(k)[y] - 1/k
    scores, preds = [], []
    for lam in (.04, .4):
        inv = np.linalg.inv(K[:len(a)] + lam*np.eye(len(a)))
        weights = inv@labels
        loo = labels - weights/np.diag(inv)[:, None]
        out = K[len(a):]@weights
        for t in (1., 3., 6., 12.):
            p = softmax(loo*t)
            scores.append(np.log(p[np.arange(len(y)), y]+1.e-12).sum())
            preds.append(softmax(out*t))
    return np.einsum('i,ijk->jk', softmax(np.array(scores)*.5), preds)


def codes(x, directions, kind, n):
    """One categorical key per row per projection pair. Include padded positions."""
    # Evaluate directions shared across positions. Each candidate has two heads.
    raw = (x.reshape(-1, 4) @ directions.reshape(-1, 4).T)
    raw = raw.reshape(len(x), 8, -1, 2)
    if kind == "content":
        value = raw.max(axis=1)
        # Quantile boundaries from observed rows only.
        idx = np.arange(1, 8)*n//8
        cuts = np.partition(value[:n], idx, axis=0)[idx]
        keys = sum((value > cut).astype(np.int16) for cut in cuts)
    else:
        keys = raw.argmax(axis=1).astype(np.int16)
    a, b = keys.transpose(2, 0, 1)
    return ((a-b+7) if kind == "offset" else (8*a+b)).T


def table(keys, labels, k):
    n = len(labels)
    r = np.arange(len(keys))
    starts = (r*64*k)[:, None]
    index = starts + keys[:, :n]*k + labels
    freq = np.bincount(index.ravel(), minlength=len(r)*64*k).reshape(-1, 64, k)
    size = freq.sum(2)
    score = GAMMA[.25][freq].sum((1, 2))-GAMMA[.25*k][size].sum(1)
    return score, freq


def classifier(x, y, q, k, seed, kind, width=192):
    """Sequential model search with categorical readout learned on each task."""
    r = np.random.default_rng(seed)
    observed = (x != 0).any((0, 1))
    n = len(x)
    best, bank, counts = None, None, None
    for t, spread in enumerate((None, .4, .18, .08, .035)):
        # Double first generation to seed a diverse population.
        trial = r.normal(size=(width*(2 if t==0 else 1), 2, 4)) * observed
        if t and kind != "random":
            parent = r.choice(len(best), width, p=softmax(best / max(1., np.sqrt(n)/5)))
            trial = bank[parent] + spread * trial
        trial = (trial / np.linalg.norm(trial, axis=2, keepdims=True)).astype('f')
        logp, hist = table(codes(x, trial, kind, n), y, k)
        if t:
            trial = np.concatenate([bank, trial])
            logp = np.r_[best, logp]
            hist = np.concatenate([counts, hist])
        keep = np.argsort(-logp)[:32]
        best, bank, counts = logp[keep], trial[keep], hist[keep]
    keys = codes(np.concatenate([x, q]), bank, kind, n)[:, n:]
    p = counts[np.arange(len(bank))[:, None], keys] + .25
    pred = p / p.sum(2, keepdims=True)
    return np.einsum("i,ijk->jk", softmax(best/max(1., np.sqrt(n)/8)), pred)


def run_one(seed, independent=False):
    x, y, q, truth, k, info = world(seed, independent)
    out, times = {}, {}
    for n in PREFIXES:
        row = {}
        for model in ARMS:
            start = time.process_time()
            if k == 1:
                p = np.ones((len(q), 1))
            elif model == "kernel":
                p = kernel(x[:n], y[:n], q, k)
            else:
                p = classifier(x[:n], y[:n], q, k, seed + 129704, model)
            assert p.shape == (len(q), k) and np.allclose(p.sum(1), 1)
            row[model] = round(float(-np.log(.998*p[np.arange(len(q)), truth]+.002/k).mean()), 6)
            times[model] = times.get(model, 0.) + time.process_time()-start
        out[str(n)] = row
    return dict(seed=seed, independent=independent, **info, loss=out,
                cpu_s={k:round(v, 4) for k, v in times.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    args = ap.parse_args()
    with args.path.open("x") as f:
        for i in range(args.count):
            for regime in (False, True):
                row = run_one(args.seed+i, regime)
                print(json.dumps(row, separators=(',', ':')), file=f, flush=True)
