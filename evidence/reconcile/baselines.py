"""Partial posterior, information heuristic and likelihood mixture fits."""
import math
from random import Random
import numpy as np
from lab.linkage import decode, llr, LEVELS, check, compile_match
from work.route import digest, canonical
from .assign import fit

FIXED = ('direct', list(range(9)), [])
BLOCK = (2, 6, 10, 14, 16, 20, 24, 28)
BASE = 9*math.log(.4)
LOGN = math.lgamma(10)


def features(rows, law):
    h, x, y, b = rows.transpose(1, 0, 2)
    num = np.array(LEVELS[law])
    gains = np.log1p(24/num)[b]
    if law == 'direct':
        same = b[:, :, None] == x[:, None, :]
        return same*gains[:, :, None]
    pred = (np.abs(x[:, :, None]-y[:, None, :]) if law == 'range' else
            np.maximum(x[:, :, None], h[:, None, :]))
    return (pred[:, None, :, :] == b[:, :, None, None])*gains[:, :, None, None]


def softmax(x):
    a = np.exp(x-np.max(x))
    return a/a.sum()


def logistic(x):
    return 1/(1+np.exp(-x))


class Problem:
    def __init__(self, rows):
        self.x = np.array(rows)
        self.f = {law: features(self.x, law) for law in LEVELS}
        self.base = {law: np.log(np.array(levels)[self.x[2:, 3]]/16).sum()
                     for law, levels in LEVELS.items()}
        self.identity = llr(FIXED, self.x)

    def laws(self, paid):
        positive, _, _ = decode(paid)
        scores = [math.log(2)+self.base['direct']+self.identity[positive].sum()]
        modes, margins, bills = {}, {}, {}
        for law, f in self.f.items():
            cost = f[positive].sum(axis=0)
            p, q, val, z, marg = fit(cost, True)
            evidence = self.base[law]+len(positive)*BASE+z-LOGN*(cost.ndim-1)
            scores.append(evidence)
            modes[law] = (law, p, q)
            margins[law] = marg
            bills[law] = dict(mode=val, partition=z, marginal=digest(marg.astype('<f8').tobytes()))
        weights = softmax(np.array(scores))
        return weights, modes, margins, bills

    def offers(self, paid):
        prob, _, posterior, costs = self.laws(paid)
        linked = prob[0]*np.exp(self.identity)
        value = np.zeros(len(self.x))
        for w, (law, f) in zip(prob[1:], self.f.items(), strict=True):
            post = posterior[law]
            ratio = np.exp(f)*.4
            tilted = ratio*post
            z = tilted.reshape(len(f), 9, -1).sum(axis=-1)
            check(np.all(z > 0))
            mass = w*z.prod(axis=1)
            # KL of the tilted local distribution to the old one, including zero prior edges.
            divergence = ((tilted*np.log(ratio)).reshape(len(f), 9, -1).sum(axis=-1)/z
                          - np.log(z)).sum(axis=1)
            value += mass*np.maximum(divergence, 0.)
            linked += mass
        return value/(1+linked), linked/(1+linked), prob.tolist(), costs

    def mixture(self, paid, law):
        yes, no, _ = decode(paid)
        f = self.f[law]
        unknown = [j for j in range(2, 48) if j not in yes and j not in no]
        r = Random(2906140)
        starts = [np.zeros(48), np.full(48, .5)]
        starts.extend(np.array([float(r.randrange(2)) for _ in range(48)]) for _ in range(2))
        best = -np.inf
        winner = None
        trials = []
        for w in starts:
            steps = []
            seen = set()
            for _ in range(6):
                w[:2] = 0.
                w[yes] = 1.
                w[no] = 0.
                matrix = np.tensordot(w, f, axes=1)
                p, q, *_ = fit(matrix)
                model = law, p, q
                logits = llr(model, self.x)
                objective = self.base[law]+logits[yes].sum()+np.logaddexp(0., logits[unknown]).sum()
                objective -= len(unknown)*math.log(2)
                tag = tuple(p+q)
                steps.append([p, q, float(objective), tag in seen])
                if objective > best:
                    winner = model
                    best = objective
                if tag in seen:
                    break
                seen.add(tag)
                w[:] = logistic(logits)
            trials.append(steps)
        return winner, float(best-LOGN*(f.ndim-2)), trials

    def select(self, paid):
        yes, no, _ = decode(paid)
        unknown = [i for i in range(2, 48) if i not in yes and i not in no]
        prob, modes, post, stats = self.laws(paid)
        best_law = ('installed', *LEVELS)[prob.argmax()]
        proposals = dict(installed=FIXED, direct=modes['direct'])
        scores = dict(installed=float(self.base['direct']+self.identity[yes].sum()+
                  np.logaddexp(0., self.identity[unknown]).sum()-len(unknown)*math.log(2)+math.log(2)))
        em = dict(installed=FIXED)
        margin = dict(installed=FIXED)
        for law in LEVELS:
            p, q, *_ = fit(post[law])
            margin[law] = law, p, q
            em[law], scores[law], stats[law]['trials'] = self.mixture(paid, law)
        modes['installed'] = FIXED
        proposals.update(mode=modes[best_law], marginal=margin[best_law], em=em[best_law],
                         joint=em[max(scores, key=scores.get)])
        graphs = {a: (s, compile_match(s).dump()) for a, s in proposals.items()}
        return graphs, dict(law=prob.tolist(), stats=stats, mode=modes, margin=margin,
                            best=best_law, em=em, score=scores)


def order(data, inspect, buyer, freeze=None):
    check(buyer in ('uniform', 'blind', 'active'))
    history, events = [], []
    for j in range(32):
        event = {}
        if j < 2 or buyer == 'uniform':
            index = j
        else:
            if j == 2 or (buyer == 'active' and j in BLOCK):
                value, forecast, weights, costs = data.offers(history)
                queue = [int(i) for i in np.argsort(-value, kind='stable')
                         if i not in {a for a, v in history}]
                event = dict(order=queue.copy(), model=weights, post=costs,
                             value=value.tolist(), forecast=forecast.tolist())
            index = queue.pop(0)
        events.append(dict(before=digest(canonical([history, index, event])), choice=index, details=event))
        history.append((index, inspect(index)))
        if freeze is not None and len(history) in (16, 32):
            freeze(tuple(history))
    return history, events
