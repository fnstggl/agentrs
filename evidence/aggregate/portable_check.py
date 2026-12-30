"""Cross-check portable.xz.b64 against published donors, direct arithmetic and a KKT fit."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
from random import Random
import numpy as np
from lab import indicator as api
from lab.graph import check
from work.route import digest
if __package__:
    from . import portable as run
else:
    import portable as run


TRIPLES = list(permutations(range(12), 3))
SELECT = 'if(x1,x0,x2)'
STORE = 'and(x2,latch(0,x1,x0))'
MIX = frozenset(Random(43217).sample(range(len(TRIPLES)), 660))
PLAIN = [['plain', i, (i+1) % 12, (i+2) % 12] for i in range(12)]


def columns(words, terms):
    bits = ((np.asarray(words)[:, :, None] >> np.arange(12)) % 2).astype(bool)
    a, b, c = np.asarray([t[1:] for t in terms]).T
    state = np.zeros((len(words), len(terms)), dtype=bool)
    for tick in bits.transpose(1, 0, 2):
        state = np.where(tick[:, b], tick[:, a], state)
    kind = np.array([t[0] for t in terms])
    check(set(kind) <= {'plain', 'select', 'store'})
    return np.where(kind == 'store', state & tick[:, c], np.where(
        (kind == 'select') & ~tick[:, b], tick[:, c], tick[:, a])).astype(float)


def fit(x, y):
    """Explicit equality multiplier. The uniform prior is constant on sum(w)=8."""
    n = x.shape[-1]
    block = np.ones(x.shape[:-2]+(n+1, n+1))
    xt = np.swapaxes(x, -1, -2)
    block[..., :n, :n] = xt @ x + np.eye(n)
    block[..., -1, -1] = 0
    rhs = np.full(x.shape[:-2]+(n+1, 1), 8., dtype=float)
    rhs[..., :-1, 0] = xt @ y
    return np.linalg.solve(block, rhs)[..., :-1, 0]


def minimum(words, y, op):
    if op == '':
        return {'attempts': 0}, []
    check(op in ('mixed', STORE, SELECT))
    def kind(i):
        return 'select' if (i in MIX if op == 'mixed' else op == SELECT) else 'store'
    terms = [[kind(i), *t] for i, t in enumerate(TRIPLES)]
    x = np.empty((1320, 16, 13))
    x[:, :, :-1] = columns(words, PLAIN)
    x[:, :, -1] = columns(words, terms).T
    w = fit(x, y)
    scores = np.square((x @ w[..., None])[..., 0]-y).sum(-1).round(10)
    i = int(scores.argmin())
    return dict(attempts=1320, choice=i, minimum=float(scores[i]),
                ties=int((scores == scores[i]).sum())), [terms[i]]


def draw(seed, count, width):
    rng = Random(seed)
    return [[rng.randint(0, 4095) for _ in range(width)]
            for _ in range(count)]


def verify_case(row, source, charges):
    g, law = row['g'], row['law']
    rng = Random(807121+g)
    old = rng.sample(TRIPLES, 8)
    invert = 1-rng.randint(0, 1)
    perm = Random(3185200+g).sample(range(12), 12)
    links = Random(1207121+g).sample(TRIPLES, 8)
    names = [tuple(perm[j] for j in t) for t in links]
    check(len(set(names)) == 8 and set(names) != set(old))
    true_terms = [[law, *t] for t in names]
    inputs = [[0]*4, [4095]*4, [0,0,0,1365], [0,0,4095,1365]] + draw(3285200+g, 28, 4)
    goals = draw(3385200+g, 256, 12)
    def code(y):
        return (8-y if invert else y).astype(int)
    y = columns(inputs, true_terms).sum(1)
    target = code(columns(goals, true_terms).sum(1))
    check(row['paid'] == [[w, v] for w, v in zip(inputs, code(y).tolist(), strict=True)])
    check(row['prefix'] == run.sha(row['paid'][:16]) and row['goals'] == run.sha(goals))
    check(row['freeze'] == run.sha([row['paid'][:16], row['commit']]))
    check(row['y'] == ''.join(map(str, target)))
    other = {'select': ('store', 'plain'), 'store': ('select', 'plain'),
             'plain': ('select', 'store')}[law]
    extrema, graphs = {}, {}
    check(set(row['commit']) == {'live', 'gaussian'})
    for method in ('live', 'gaussian'):
        group = row['commit'][method]
        check(set(group) == {'intact', 'deleted', 'none', 'wrong', 'sham', 'restored',
                             'misleading', 'irrelevant', 'mixed'})
        for arm, graph in group.items():
            donor = {'misleading': other[0], 'irrelevant': other[1]}.get(arm, law)
            token = source[donor][method]['payload'] if arm not in ('mixed', 'none') else ''
            check(graph['payload'] == token and token in ('', SELECT, STORE))
            query = 'mixed' if arm == 'mixed' else token
            if query not in extrema:
                extrema[query] = minimum(inputs[:16], y[:16], query)
                charges['distinct_searches'] += int(bool(query))
            trace, extra = extrema[query]
            check(trace == graph['trace'])
            charges['logical_attempts'] += trace['attempts']
            if extra and arm == 'wrong':
                k, a, b, c = extra[0]
                extra = [[k, c, b, a]]
            terms = PLAIN + ([] if arm == 'deleted' else extra)
            check(terms == graph['terms'])
            key = run.sha(terms)
            if key not in graphs:
                vm = api.assemble(terms)
                raw = vm.dump().encode()
                hist, fresh = columns(inputs, terms), columns(goals, terms)
                for words, matrix in ((inputs, hist), (goals, fresh)):
                    check(np.array_equal(api.matrix(vm, len(terms), words), matrix))
                graphs[key] = vm, raw, hist, fresh
                charges['recipient_distinct_graphs'] += 1
            vm, raw, hist, fresh = graphs[key]
            check([digest(raw), len(raw), len(vm.ops), len(vm.initial)] ==
                  [graph['raw'], graph['size'], graph['nodes'], graph['cells']])
            for cap in (16, 32):
                head = graph['early'] if cap == 16 else row['late'][method][arm]
                w = fit(hist[:cap], y[:cap])
                check(np.max(np.abs(head['w']-w)) < 1e-10 and head['flip'] == invert)
                score = row['score'][method][arm][str(cap)]
                predicted = code(np.floor(np.clip((fresh @ w).round(10), 0, 8)+.5))
                check(score == dict(p=''.join(map(str, predicted)), hits=int((predicted == target).sum()),
                                    absolute=int(np.abs(target-predicted).sum())))
                charges['cold_heads'] += 1
                charges['held_predictions'] += len(goals)
        for a,b in [('sham','intact'), ('restored','intact'), ('deleted','none')]:
            check(group[a]['raw'] == group[b]['raw'] and group[a]['early'] == group[b]['early'])
            check(row['late'][method][a] == row['late'][method][b])
            check(row['score'][method][a] == row['score'][method][b])


def verify(src):
    rows = run.unpack(src/'portable.xz.b64')
    check(rows['plan'] == run.PLAN == digest((src/'portable.md').read_bytes()))
    check(run.report(rows) == json.loads((src/'portable.json').read_bytes()))
    check([(r['g'], r['law']) for r in rows['rows']] ==
          [(g, k) for g in range(16) for k in ('select','store','plain')])
    fetch = run.read_source()
    donors, cost = run.sources(fetch)
    check(rows['donors'] == donors and rows['upstream'] == cost)
    total = Counter()
    for row in rows['rows']:
        g, law = row['g'], row['law']
        for method in ('live', 'gaussian'):
            src_terms = fetch(f'transfer/{g}-{law}-{method}.json')[0]['16']['terms']
            forms = [SELECT if t[0] == 'select' else STORE for t in src_terms if t[0] != 'plain']
            check(donors[str(g)][law][method]['payload'] == (forms[0] if forms else ''))
            total['donor_digests'] += 1
        verify_case(row, donors[str(g)], total)
    print(run.sha(rows), json.dumps(total, sort_keys=True))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('records', nargs='?', type=Path, default=Path(__file__).parent)
    verify(ap.parse_args().records)
