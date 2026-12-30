"""Public synthetic checks independent of application data or measured panels."""
import json
from random import Random

if __package__:
    from .shuttle_sat import solve
else:
    from shuttle_sat import solve


def device(key, kind):
    r = Random(f'solver/test-cold/{key}/{kind}')
    p = tuple(tuple(r.sample(range(8), 8)) for _ in range(3))
    special, auxiliary = r.sample(range(3), 2)
    if kind == 'plain':
        special = auxiliary = -1
    elif kind == 'load':
        auxiliary = r.randrange(8)
    return kind, p, special, auxiliary, r.randrange(2)


def direct(spec, mask, buttons):
    """Use direct bit scattering for inverse steps."""
    kind, perm, special, auxiliary, polarity = spec
    result = []
    memory = 0
    for x in buttons:
        gate = (mask >> auxiliary) & 1 if kind == 'load' else memory
        p = perm[x]
        if x == special and gate:
            mask = sum(((mask >> j) & 1) << p[j] for j in range(8))
        else:
            mask = sum(((mask >> p[j]) & 1) << j for j in range(8))
        result.append((mask & 1) ^ polarity)
        memory ^= int(kind == 'memory' and x == auxiliary)
    return tuple(result)


def inputs(r, n, length):
    return [(r.randrange(256),tuple(r.randrange(3) for _ in range(length))) for _ in range(n)]


def sample(key, kind):
    truth = device(key, kind)
    r = Random(f'solver/test-cold/input/{key}')
    return truth, [(m,w,direct(truth,m,w)) for m,w in inputs(r,32,4)]


def vector(spec, probes):
    return sum(b << (i*6 + j) for i,(m,w) in enumerate(probes)
               for j,b in enumerate(direct(spec,m,w)))


def medoid(models, probes):
    vectors = [vector(spec, probes) for spec in models]
    seen = set(vectors)
    distances = {v:sum((v^u).bit_count() for u in seen) for v in seen}
    return models[min(range(len(models)), key=lambda i: distances[vectors[i]])], len(seen)


def smoke():
    out = []
    for key in range(6):
        probes = inputs(Random(f'cold/unlabelled/{key}'), 64, 6)
        goals = inputs(Random(f'cold/score/{key}'), 64, 6)
        for kind in ('plain','memory','load'):
            hidden, rows = sample(key, kind)
            for n in (16,32):
                models, s = solve(rows[:n], count=128, budget=50000)
                if not models or s['complete'] and hidden not in models:
                    raise ValueError('lost feasible model')
                if any(direct(z,m,w) != y for z in models for m,w,y in rows[:n]):
                    raise ValueError('paid trace mismatch')
                chosen, distinct = medoid(models, probes)
                target = vector(hidden, goals)
                def hits(z):
                    return 384 - (vector(z,goals)^target).bit_count()
                out.append(dict(seed=key, n=n, kind=kind, stop=s['stop'], conflicts=s['conflicts'],
                                models=len(models), modes=s['distinct_modes'], forecasts=distinct,
                                contains_truth=hidden in models, first=hits(models[0]), medoid=hits(chosen)))
    return out


if __name__ == '__main__':
    print('[\n' + ',\n'.join(json.dumps(row, sort_keys=True) for row in smoke()) + '\n]')
