"""Which row should be labelled next? (results/swm3/v3cpu/DESIGN_ASKS.md) A committee of forecasters with weights says for every open row how much its label would tell about *which of them is right* (the mutual information of label and forecaster).
Several rows are chosen at a time: after each choice an answer is imagined, drawn from one member of the committee, and the weights are revised by it, so that the next row asks something else. No label of an open row is ever looked at"""
import numpy as np


def told(w, P):
    """w [members], P [members, rows, k] -> how much the label of every row tells about the member, in nats"""
    h = lambda p: -(p * np.log(np.maximum(p, 1e-12))).sum(-1)
    return h(np.tensordot(w, P, 1)) - np.tensordot(w, h(P), 1)


def choose(w, P, many, seed=0):
    """-> ``many`` different rows, best first"""
    g, w, open_, out = np.random.default_rng(seed), np.asarray(w, float) / np.sum(w), np.ones(P.shape[1], bool), []
    P = np.maximum(np.asarray(P, float), 1e-6)
    P = P / P.sum(-1, keepdims=True)
    for _ in range(many):
        v = np.where(open_, told(w, P), -np.inf)
        i = int(v.argmax())
        out.append(i)
        open_[i] = False
        c = g.choice(P.shape[2], p=P[g.choice(len(w), p=w), i])                              # an imagined answer
        w = w * P[:, i, c]
        w = w / w.sum()
    return out


def spread(U, have, many):
    """Rows far from all labelled ones, one after another: the question of a learner without any theory"""
    d, out = ((U[:, None] - U[list(have)][None]) ** 2).sum(-1).min(1), []
    for _ in range(many):
        i = int(d.argmax())
        out.append(i)
        d = np.minimum(d, ((U - U[i]) ** 2).sum(-1))
    return out
