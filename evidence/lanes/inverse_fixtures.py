"""Independent public fixtures for the layered inverse, without host or pilot inputs."""
from random import Random
import json

if __package__:
    from . import inverse
else:
    import inverse


def score(graph, prior, now):
    """Evaluate both waves explicitly from a cold start, reading saved decisions."""
    saved = {}
    for wave in (prior, now):
        values = list(wave)
        for s, stage in enumerate(graph):
            for i, j, lag in stage:
                decision = values[i] > values[j]
                swap = saved.get((s, i, j), False) if lag else decision
                saved[s, i, j] = decision
                if swap:
                    values[i], values[j] = values[j], values[i]
    return values


def create(seed, kind=0, n=32, law='iid'):
    rng = Random(9444072+seed)
    graph = []
    for _ in range(4):
        z = rng.sample(range(8), 8)
        edges = [[k, j, 0] for k, j in zip(z[::2], z[1::2])]
        graph.append(sorted(edges, key=lambda x: min(x[:2])))
    if kind == 1:
        for k in rng.sample(range(4), 2):
            graph[-1][k][2] = 1
    if kind == 2:
        graph = [[[i, i+1, 0] for i in range(0, 8, 2)]]
    rows = []
    for k in range(n):
        a, b = (rng.sample(range(8), 8) for _ in range(2))
        if k == 0:
            a = b = [0]*8
        elif k <= 7 or law == 'repeat':
            a = b
        elif law == 'zero':
            a = [0]*8
        elif law == 'ties':
            a, b = ([rng.randrange(8) for _ in range(8)] for _ in range(2))
        rows.append([a, b, score(graph, a, b)])
    return graph, rows


def results():
    cases = [(0, 0, 16, 'iid'), (1, 1, 16, 'ties'), (2, 0, 16, 'repeat'),
             (3, 1, 16, 'zero'), (4, 2, 32, 'iid'), (10, 0, 8, 'iid')]
    for args in cases:
        graph, rows = create(*args)
        candidates, work = inverse.bank(rows)
        best, rank = inverse.choose(candidates, work['weights'])
        if not work['complete'] or inverse.signature(graph) not in map(inverse.signature, candidates):
            raise ValueError('missing witness')
        if not all(score(g, a, b) == y for g in candidates for a, b, y in rows):
            raise ValueError('bad witness')
        item = dict(args=args, records=inverse.digest(rows), compatible=work['classes'],
                    direct=work['direct'], delayed=work['delayed'], bank=inverse.digest(candidates),
                    primary=rank['primary_classes'], ranking_exact=rank['ranking_exact'],
                    medoid=inverse.digest(best), truth_equivalent=inverse.separate(graph, best) is None)
        item['search'] = {k: work[k] for k in ('first_stages', 'local_patterns', 'local_rows',
                                               'witnesses', 'joins', 'triples', 'final_tests',
                                               'pair_rows', 'completions')}
        yield item


if __name__ == '__main__':
    print(json.dumps(list(results()), sort_keys=True, indent=2))
