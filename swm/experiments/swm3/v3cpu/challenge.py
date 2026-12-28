"""Command for the blind challenge (swm2/v3cpu/challenge.py). The laws here are toys: they serve to check a runner, C1 has others.

  challenge.py dev DIR                          development rows: DIR/public.npz (what a researcher gets), DIR/private.npz (what the judge keeps), DIR/answers.npz of a stand-in researcher, DIR/verdict.json
  challenge.py judge PUBLIC PRIVATE ANSWERS     verdict on answers; format: arrays named CONDITION/logp, CONDITION/graph, CONDITION/action, CONDITION/work and "digest" """
import hashlib
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]

from swm2.v3cpu import challenge as CH                                                       # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402


def law(r):
    """Toy: one number of one position, or the mean of one number over all positions"""
    p, c, s = int(r.integers(CH.L)), int(r.integers(CH.CH)), r.choice((-1, 1))
    f = (lambda x: s * x[:, p, c]) if r.random() < .5 else (lambda x: s * x[:, :, c].mean(1))
    f.name = f"{p}{c}{s}"
    return f


def features(x):
    f = np.concatenate([x.reshape(len(x), -1), x.mean(1)], 1)
    return (f - f.mean(0)) / (f.std(0) + 1e-6)


def fit(X, y, k, Xq, only=None):
    """The best single feature by the evidence of the rows seen, ridge on it (a stand-in for a graph) -> forecast, name of the feature"""
    F = features(np.concatenate([X, Xq]))
    a, b, Y = F[:len(X)], F[len(X):], np.eye(CH.C)[y]
    score = [np.abs(np.corrcoef(a[:, j], Y[:, 0])[0, 1]) if a[:, j].std() > 1e-6 and Y[:, 0].std() > 0 else 0 for j in range(F.shape[1])]
    j = int(np.argmax(score)) if only is None else only
    d = np.exp(-(b[:, j][:, None] - a[:, j][None]) ** 2 / .3) + 1e-3
    p = (d @ Y + .5 * Y.mean(0)) / (d.sum(1, keepdims=True) + .5) + 1e-3
    p[:, k:] = 0
    return np.log(np.maximum(p / p.sum(1, keepdims=True), 1e-300)).clip(-600), j


def answers(pub, uses=True, n=32):
    P = len(pub["k"])
    out = {c: dict(logp=np.zeros((P, 2, pub["Xq"].shape[1], CH.C)), graph=np.zeros((P, 2), object), action=np.zeros((P, 2), object), work=np.full((P, 2), 10)) for c in CH.NEED}
    for i in range(P):
        X, k, Xq = pub["X"][i], int(pub["k"][i]), pub["Xq"][i]
        early = fit(X[:8], pub["y"][i, 0, :8], k, Xq)[1]
        found = [fit(X[:n], pub["y"][i, t, :n], k, Xq)[1] if uses else early for t in (0, 1)]
        for t in (0, 1):
            for c in CH.NEED:
                j = {"own": found[t], "restart": early, "late": found[1 - t], "graph": found[1 - t]}.get(c, early)
                out[c]["logp"][i, t] = fit(X[:n], pub["y"][i, t, :n], k, Xq, j)[0]
                out[c]["graph"][i, t], out[c]["action"][i, t] = j, "replace" if j != early else "stop"
    return out | {"digest": CH.digest(pub)}


def store(f, a):
    np.savez_compressed(f, **{k if isinstance(v, (str, np.ndarray)) else f"{k}/{q}": np.asarray(x).astype(np.float32) if q == "logp" else np.asarray(x).astype(str) if np.asarray(x).dtype == object else x
                              for k, v in a.items() for q, x in (v.items() if isinstance(v, dict) else [("", v)])})


def read(f):
    z, out = np.load(f), {}
    for k in z.files:
        c, _, q = k.partition("/")
        if q:
            out.setdefault(c, {})[q] = z[k]
        else:
            out[c] = str(z[k]) if z[k].ndim == 0 else z[k]
    return out


def dev(d):
    os.makedirs(d, exist_ok=True)
    p = lambda n: os.path.join(d, n)
    pub, priv = CH.make(law, b"development", pairs=48)
    store(p("public.npz"), pub)
    store(p("private.npz"), priv)
    store(p("answers.npz"), answers(read(p("public.npz"))))
    return verdict(p("public.npz"), p("private.npz"), p("answers.npz"))


def verdict(public, private, given):
    return {"public_digest": CH.digest(read(public)), "answers_sha256": hashlib.sha256(open(given, "rb").read()).hexdigest(), "result": CH.judge(read(public), read(private), read(given))}


if __name__ == "__main__":
    receipt = pins.preflight()
    o = dev(sys.argv[2]) if sys.argv[1] == "dev" else verdict(*sys.argv[2:5])
    text = json.dumps({"read_with": receipt, **o}, indent=1)
    if sys.argv[1] == "dev":
        open(os.path.join(sys.argv[2], "verdict.json"), "w").write(text + "\n")
    print(text)
