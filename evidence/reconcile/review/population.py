"""Exact fresh-input accuracy for the observed preflight EM and joint locks."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

if __package__:
    from .preflight import BUY, FIX, KIND, digest, require
else:
    from preflight import BUY, FIX, KIND, digest, require


def add(x, y):
    z = Counter()
    for i, a in x.items():
        for j, b in y.items():
            z[i+j] += a*b
    return z


@lru_cache(maxsize=None)
def success(law, first, second):
    """Maps on the union of affected channels, indexed in true channel coordinates."""
    func, points, threshold = {
        'direct': (lambda a, b: a, (1, 1, 1, 1), 5),
        'range': (lambda a, b: abs(a-b), (6, 5, 6, 8), 26),
        'peak': (max, (21, 15, 12, 10), 56)
    }[law]
    mass = Counter(func(a, b) for a, b in product(range(4), repeat=2))
    k = len(first)
    require(k <= 3 and sorted(first) == sorted(second) == list(range(k)), 'scope exceeded')
    def channel(t, c, same):
        scale = 40 if same else 16
        num = mass[c]+24*(same and t == c)
        return Counter({points[c]: num, 0: scale-num})
    answer = Fraction()
    for linked in (False, True):
        ordinary = Counter()
        for t, freq in mass.items():
            ordinary.update({j: freq*w for j, w in channel(t, t, linked).items()})
        changed = Counter()
        for raw in product(range(4), repeat=2*k):
            states = Counter({0: 1})
            for i in range(k):
                truth = func(raw[i], raw[k+i])
                belief = func(raw[first[i]], raw[k+second[i]])
                states = add(states, channel(truth, belief, linked))
            changed.update(states)
        hist = changed
        for _ in range(9-k):
            hist = add(hist, ordinary)
        total = sum(hist.values())
        require(total == (16*(40 if linked else 16))**9, 'normalization')
        answer += Fraction(sum(v for j, v in hist.items() if (j >= threshold) == linked), 2*total)
    return answer


def inspect(folder):
    result = {}
    changed = {}
    for k in KIND:
        law = k if k in KIND[2:] else 'direct'
        upper = success(law, (), ())
        entry = dict(privileged=str(upper))
        for buyer, cap in product(BUY, ('16', '32')):
            quality = []
            for g in range(16):
                r = Random(2606140+g)
                p, q = [r.sample(range(9), 9) for _ in range(2)]
                if k in KIND[:2]:
                    p = FIX[1]
                if law == 'direct':
                    q = []
                tape, _ = json.loads((folder/'base'/f'{g}-{k}-{buyer}.json').read_bytes())
                graphs = tape['locks'][cap]['graphs']
                require(graphs['em'] == graphs['joint'], 'separate fits')
                other, x, z = graphs['em']['spec']
                require(law == other and sorted(p) == sorted(x) and sorted(q) == sorted(z), 'wrong law')
                affected = [i for i in range(9) if p[i] != x[i] or (q and q[i] != z[i])]
                def local(source, guess):
                    return tuple(affected.index(source.index(guess[i])) for i in affected)
                a, b = local(p, x), local(q, z) if q else tuple(range(len(affected)))
                u = success(law, a, b)
                require(u <= upper, 'dominance')
                if affected:
                    changed[f'{g}-{k}-{buyer}-{cap}'] = [a, b, str(u), graphs['em']['key']]
                quality.append(u)
            mean = sum(quality)/16
            entry[buyer+'-'+cap] = dict(accuracy=str(mean), gap=float(upper-mean),
                                        tied=quality.count(upper))
        result[k] = entry
    return dict(laws=result, changes=changed, digest=digest(changed))


if __name__ == '__main__':
    print(json.dumps(inspect(Path(sys.argv[1])), sort_keys=True, separators=(',', ':')))
