"""Can previous labels teach which latent addresses should generalize to each other?"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from probe import world, table, codes, softmax

MARKS = (0, 4, 16, 64)


def sample(x, seed, count):
    rng = np.random.default_rng(seed)
    active = np.any(x != 0, axis=(0, 1))
    weights = rng.normal(size=(count, 2, 4)) * active
    return (weights / np.linalg.norm(weights, axis=2, keepdims=True)).astype('f')


def experience(seed):
    """A solved task contributes one Gram matrix. No query or true address used."""
    x, y, _, _, k, _ = world(seed)
    x, y = x[:512], y[:512]
    d = sample(x, seed+19113, 512)
    score, count = table(codes(x, d, 'address', len(x)), y, k)
    # The posterior is approximate. Marginalize which role came first by
    # averaging each estimate with its reflection, since both orderings fit.
    mass = softmax(score/3.)
    mean = (count+.25)/(count.sum(2, keepdims=True)+.25*k) - 1/k
    gram = np.sum(mass[:, None, None]*(mean @ mean.transpose(0, 2, 1)), 0)
    rev = np.arange(64).reshape(8, 8).T.flatten()
    return .5*(gram+gram[rev][:, rev])


def prior(hist):
    G = np.eye(64)*.25 + hist
    d = np.sqrt(G.diagonal())
    return G/(d[:, None]*d[None, :])


def predict(K, keys, labels, k):
    # Gaussian ridge fit across codes, reweighted across latent directions.
    m = len(labels)
    known = keys[:, :m]
    gram = K[known[:, :, None], known[:, None, :]]
    V = np.linalg.inv(gram+.25*np.eye(m))
    targets = np.eye(k)[labels] - 1/k
    coef = V @ targets
    loo = targets - coef / np.diagonal(V, axis1=1, axis2=2)[:, :, None]
    evidence = np.log(softmax(3*loo)[:, np.arange(m), labels]).sum(1)
    r = np.argsort(-evidence)[:48]
    cross = K[keys[r, m:, None], known[r, None, :]]
    return np.einsum('m,mij->ij', softmax(evidence[r]*.5), softmax(3*(cross @ coef[r])))


def run(seed, practice_count=64):
    hist, reps, costs = np.zeros((64, 64)), {0: np.eye(64)}, {}
    start = time.process_time()
    for t in range(1, practice_count+1):
        hist += experience(seed+t)
        if t in MARKS:
            reps[t] = prior(hist)
            costs[t] = time.process_time()-start
    return reps, costs


def assess(reps, seed):
    x, y, q, truth, k, meta = world(seed)
    _, alt, _, test, classes, _ = world(seed, True)
    conditions = {"order": (y, truth, k), "codebook": (alt, test, classes)}
    r = np.random.default_rng(seed+991).permutation(64)
    all_k = {**reps, 'scrambled': reps[64][r][:, r]}
    out = {}
    for n in (8, 32):
        d = sample(x[:n], seed+3081, 256)
        keys = codes(np.concatenate((x[:n], q)), d, 'address', n)
        for family, (labels, actual, cls) in conditions.items():
            data = out.setdefault(family, {})[n] = {}
            for t, K in all_k.items():
                p = predict(K, keys, labels[:n], cls)
                data[t] = round(float(-np.log(p[np.arange(len(q)), actual]).mean()), 6)
    return dict(seed=seed, **meta, losses=out)


if __name__ == '__main__':
    # Nested experiences on four independent practice streams, disjoint target tasks.
    base = int(sys.argv[1])
    count = int(sys.argv[2])
    with Path(sys.argv[3]).open('x') as h:
        for r in range(4):
            t0 = time.process_time()
            reps, cost = run(base+r*1000)
            for j in range(count):
                record = assess(reps, base+r*1000+500+j)
                print(json.dumps(dict(stream=r, **record, training=cost, cumulative_cpu=time.process_time()-t0),
                                 separators=(',', ':')), file=h, flush=True)
