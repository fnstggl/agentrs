"""Independent replay of the one-inquiry comparison, conditional on archived 15-prefix banks."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
from math import fsum, isclose, log, prod
from pathlib import Path
from random import Random
import sys

import numpy as np

KINDS = ('guard', 'copy', 'keep', 'invert', 'route')
ARMS = ('original', 'blind', 'entropy', 'value', 'late', 'repeat')
CAPS = (16, 24, 32)
OPS = dict(add=np.add, sub=np.subtract, min=np.minimum, max=np.maximum)


def check(flag, message):
    if not flag:
        raise ValueError(message)


def stamp(x):
    return sha256(json.dumps(x, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())[0]


def formula(tree, rows):
    if type(tree) is int:
        return rows[..., tree]
    op, a, b = tree
    return OPS[op](formula(a, rows), formula(b, rows))


def run(tree, rows):
    if type(tree) is int:
        return rows[..., tree]
    state = np.zeros((3, len(rows)), dtype=np.int64)
    terms = [(formula(a, rows).T, b, formula(c, rows).T, d) for a, b, c, d in tree]
    result = []
    for t in range(rows.shape[1]):
        new = [np.where(g[t] > state[h], v[t], state[m]) for g, h, v, m in terms]
        state[:2] = np.stack(new)
        result.append(np.maximum(*new))
    return np.stack(result, axis=1)


def source(g, k):
    rng = Random(12274310+g)
    if k in ('keep', 'invert'):
        return 0, 1 if k == 'keep' else -1
    tree = []
    for j in range(2):
        a, b, c = rng.sample(range(6), 3)
        u, v = rng.choice(tuple(OPS)), rng.choice(tuple(OPS))
        trigger = [v, a, [u, b, c]] if rng.randrange(2) else [v, [u, a, b], c]
        d, e = rng.sample(range(6), 2)
        tree.append([trigger, 1-j if k == 'guard' else -1,
                     [rng.choice(tuple(OPS)), d, e], j if k == 'guard' else 1-j])
    sign = 1-2*rng.randrange(2)
    return (rng.randrange(1, 6) if k == 'route' else tree), sign


def sample(rng, length=8):
    return [[rng.randrange(-3, 4) for _ in range(6)] for _ in range(length)]


def designs(g):
    rng = Random(12974310+g)
    x = [[[0]*6 for _ in range(8)], [[0]*6 for _ in range(7)]+[[3]*6]]
    while len(x) < 32:
        a, b = sample(rng), sample(rng)
        x.append(a)
        for j in range(6):
            x.append([r[:j]+[s[j]]+r[j+1:] for r, s in zip(a, b)])
    rng = Random(13274310+g)
    slate = [x[15]]+[sample(rng) for _ in range(31)]
    rng = Random(12374310+g)
    return x[:32], slate, np.array([sample(rng, 13) for _ in range(128)])


@lru_cache(None)
def counts(n):
    grid = np.array(list(product(range(-3, 4), repeat=n)), dtype=np.int8)
    table = Counter()
    for p in permutations(range(n)):
        for u in OPS:
            if n == 2:
                table[formula([u, *p], grid).tobytes()] += 1
            else:
                a, b, c = p
                for v in OPS:
                    for expr in ([u, [v, a, b], c], [u, a, [v, b, c]]):
                        table[formula(expr, grid).tobytes()] += 1
    return grid, table


def terms(expr, n):
    def leaves(t):
        return [t] if type(t) is int else leaves(t[1])+leaves(t[2])
    channels = tuple(sorted(leaves(expr)))
    check(len(channels) == len(set(channels)) == n and 0 <= min(channels) <= max(channels) < 6,
          'bad expression')
    grid, table = counts(n)
    rows = np.zeros((len(grid), 6), dtype=np.int8)
    rows[:, channels] = grid
    code = formula(expr, rows).tobytes()
    check(table[code] > 0, 'unsupported term')
    return (channels, code), table[code]


def identify(tree):
    if type(tree) is int:
        check(0 <= tree < 6, 'bad raw')
        size = (120*3840)**2
        return ('raw', tree), size//5 if tree else 2*size
    wiring = tuple((a[1], a[3]) for a in tree)
    law = {((1, 0), (0, 1)): 'guard', ((-1, 1), (-1, 0)): 'copy'}[wiring]
    entries = [terms(a[j], 3 if j == 0 else 2) for a in tree for j in (0, 2)]
    parts = [t for t, _ in entries]
    halves = tuple(sorted((tuple(parts[:2]), tuple(parts[2:]))))
    return (law, halves), prod(w for _, w in entries)*(1+(halves[0] != halves[1]))


def votes(out, mass, ids):
    if len(ids) == 1:
        return ids[0], len(out[0])*mass[ids[0]]
    # Independent weighted frequency table at each synthetic goal.
    q = np.arange(out.shape[1])
    binmass = np.zeros((13, len(q)), dtype=np.int64)
    for i in ids:
        binmass[out[i]+6, q] += mass[i]
    scores = [int(binmass[out[i]+6, q].sum()) for i in ids]
    j = scores.index(max(scores))
    return ids[j], scores[j]


def inquiry(record, replies, mock, mass):
    total = sum(mass)
    cached = {}

    def decide(ids):
        if ids not in cached:
            cached[ids] = votes(mock, mass, ids)
        return cached[ids]

    _, old = decide(tuple(range(len(mass))))
    check((old, total*mock.shape[1]) == (record['before'], record['denominator']), 'prior utility')
    entropy, value = [], []
    for offered, item in zip(replies.transpose(1, 0, 2), record['events'], strict=True):
        partition = defaultdict(list)
        for i, row in enumerate(offered):
            partition[tuple(row.tolist())].append(i)
        forecast = [[list(y), sum(mass[i] for i in ids), *decide(tuple(ids))]
                    for y, ids in partition.items()]
        distinct = [x[1] for x in forecast]
        ent = log(total)-fsum(w*log(w) for w in distinct)/total
        check(item['predictions'] == forecast, 'reply partitions')
        check(isclose(ent, item['entropy'], abs_tol=3e-14, rel_tol=0.), 'entropy')
        # Replicate the specified arithmetical tie convention after the independent check.
        entropy.append(fsum((w/total)*(-log(w/total)) for w in distinct))
        value.append(sum(row[-1] for row in forecast))
        check(value[-1] == item['utility'], 'conditional decision')
    check((record['entropy'], record['value']) ==
          (entropy.index(max(entropy)), value.index(max(value))), 'choice')
    return decide, sum(x < old for x in value)


def grade(raw, y, fresh, truth, graph):
    costs = [int(abs(s*raw-y).sum()) for s in (1, -1)]
    sign = 1 if costs[0] <= costs[1] else -1
    answers = sign*fresh
    diff = abs(answers-truth)
    return dict(errors=costs, sign=sign, answers=stamp(answers.tolist()), sha=graph['sha'],
                complete=int((diff.sum(axis=1) == 0).sum()), hits=int((diff == 0).sum()),
                last=int((diff[:, -1] == 0).sum()), loss=int(diff.sum()))


def ambiguity(answers, mass, ids, chosen):
    # Read-only after selection. Values are integer numerators under prefix weights.
    terminal = answers[list(ids)]
    weight = np.asarray([mass[i] for i in ids], dtype=np.int64)
    total = int(weight.sum())
    values = np.stack([weight @ (terminal == v) for v in range(-6, 7)])
    best = values.max(axis=0)
    expected = values[answers[chosen]+6, np.arange(terminal.shape[1])]
    return dict(count=len(ids), mass=total, chosen_mass=mass[chosen],
                divided=int((best < total).sum()), denominator=total*terminal.shape[1],
                chosen=int(expected.sum()), best_answer=int(best.sum()))


def replay(root, g, kind, toy, summary, graphs):
    key = f'{g}-{kind}'
    tape = read(root/'paired'/f'{key}.json')
    q = read(root/'timing'/f'{key}-plan.json')
    record = read(root/'timing'/f'{key}.json')
    scores = read(root/'timing'/f'{key}-grade.json')
    old = read(root/'support/fit/paired'/f'{key}.json')
    previous = {n: read(root/f'support/{n}/paired'/f'{key}.json')['scores'] for n in (16, 32)}
    cases, trees, stats = record['cases'], q['programs'], q['stats']
    check(set(scores['arms']) == set(cases) == set(ARMS), 'arms')
    check(record['plan'] == stamp(q) and scores['lock'] == stamp(cases), 'decision hash')
    base, slate, goals = designs(g)
    hidden, orientation = source(g, kind)
    truth = orientation*run(hidden, goals)
    actual = orientation*run(hidden, np.array(base))
    check(scores['truth'] == stamp(truth.tolist()), 'truth digest')
    check(tape['x'] == base and tape['y'] == actual.tolist(), 'paired transcript')
    check(q['prefix'] == stamp([base[:15], tape['y'][:15]]) and
          q['options'] == stamp(slate), 'first 15 or slate')
    check(not q['fallback'] and stats['posterior_complete'] and not stats['sign_tie']
          and stats['canonical'] == len(trees) and stats['costs'] == [0]*len(trees), 'coverage')
    terms, mass = zip(*(identify(t) for t in trees))
    check(len(set(terms)) == len(trees) and list(mass) == stats['masses'] and
          sum(mass) == stats['total_mass'] and
          stats['weights'] == [w/sum(mass) for w in mass], 'prior weights')
    matrix = np.array(base+slate)
    raw = np.stack([run(t, matrix) for t in trees])
    fit = [np.flatnonzero((s*raw[:, :15] == actual[:15]).all(axis=(1, 2))) for s in (1, -1)]
    check(len(fit[0])+len(fit[1]) == len(trees) and set(fit[0]).isdisjoint(fit[1]), 'sign tie')
    sign = np.full((len(trees), 1, 1), -1)
    sign[fit[0]] = 1
    check(sign.ravel().tolist() == stats['signs'], 'prefix orientation')
    actual_index = terms.index(identify(hidden)[0])
    check(sign[actual_index, 0, 0] == orientation, 'truth membership')
    predicted = sign*raw
    mock = sign[:, :, 0]*np.stack([run(t, toy)[:, -1] for t in trees])
    decide, negative = inquiry(q, predicted[:, 32:], mock, mass)
    fresh = np.stack([run(t, goals) for t in trees])
    summary['sizes'][len(trees)] += 1
    summary['negative_options'] += negative
    summary['different_choices'] += int(q['value'] != q['entropy'])
    summary['value_changed'] += int(q['value'] != 0)
    entries = {}
    for arm in ARMS:
        book = cases[arm]
        idx = list(range(32))
        if arm in ('blind', 'value', 'entropy'):
            idx[15] = 32+(1 if arm == 'blind' else q[arm])
        if arm == 'late':
            idx[24] = 32+q['value']
        if arm == 'repeat':
            idx[16:] = idx[:16]
        x = matrix[idx]
        y = orientation*run(hidden, x)
        a, b = x.tolist(), y.tolist()
        check(book['x'] == a and book['y'] == b, f'transcript {arm}')
        check(book['commits'] == [stamp([a[:i], b[:i], a[i]]) for i in range(32)], 'commit')
        check(book['purchases'] == 32*int(arm != 'original'), 'charge')
        check(set(book['locks']) == set(map(str, CAPS)), 'freeze labels')
        support = (predicted[:, idx] == y).all(axis=2)
        sizes, losses, graph_ids = [], [], []
        report = {}
        for n in CAPS:
            ids = tuple(np.flatnonzero(support[:, :n].all(axis=1)).tolist())
            chosen = decide(ids)[0]
            lock = book['locks'][str(n)]
            graph = lock['graph']
            check(actual_index in ids and trees[chosen] == graph['tree'] and lock['fallback'] is None,
                  f'pooled choice {key} {arm} {n}')
            check(lock['prefix'] == stamp([a[:n], b[:n]]) and lock['count'] == len(ids)
                  and lock['mass'] == sum(mass[i] for i in ids), 'prefix and posterior')
            check(graphs.setdefault(stamp(graph['tree']), graph) == graph, 'graph record')
            if arm == 'original' and n in (16, 32):
                prior = old[str(n)]
                check(prior['graph'] == graph and stamp(prior) == lock['sha'] and
                      prior['support'] == [trees[i] for i in ids], 'original lock parity')
            sizes.append(len(ids))
            if n in (16, 32) and len(ids) > 1 and arm in ('original', 'entropy', 'value'):
                summary['ambiguity'][f'{key}/{arm}/{n}'] = ambiguity(
                    sign[:, :, 0]*fresh[:, :, -1], mass, ids, chosen)
            graph_ids.append(graph['sha'])
            for cap in CAPS:
                if n > cap:
                    continue
                r = grade(raw[chosen, idx[:cap]], y[:cap], fresh[chosen], truth, graph)
                tag = f'{n}-{cap}'
                report[tag] = r
                check(r == scores['arms'][arm][tag], f'grade {key} {arm} {tag}')
                if arm == 'original' and 24 not in (n, cap):
                    prev = previous[cap][str(n)].copy()
                    prev['answers'] = stamp(prev['answers'])
                    check(r == prev, 'original grade parity')
                tally = summary['scores'][arm][tag]
                tally.update(last_miss=128-r['last'], trace_miss=128-r['complete'],
                             tick_miss=1664-r['hits'], loss=r['loss'], paid_error=min(r['errors']),
                             sign_change=int(r['sign'] != int(sign[chosen, 0, 0])))
                if n == cap:
                    losses.append(128-r['last'])
        check(report == scores['arms'][arm], 'score keys')
        available = np.unique(sign[list(ids), :, 0]*fresh[list(ids), :, -1], axis=0)
        differences = int((available.max(axis=0) != available.min(axis=0)).sum())
        summary['decisions'][arm].update(
            purchases=book['purchases'], duplicates=32-len(set(map(stamp, a))),
            changed_16_32=int(graph_ids[0] != graph_ids[2]),
            changed_24_32=int(graph_ids[1] != graph_ids[2]),
            ambiguous_16=int(sizes[0] > 1), ambiguous_24=int(sizes[1] > 1),
            ambiguous_32=int(len(ids) > 1), divided_goals_32=differences)
        entries[arm] = [sizes, losses, differences]
    if len(trees) > 1:
        summary['non_singleton'][key] = dict(before=len(trees), entropy=q['entropy'],
                                             value=q['value'], arms=entries)


def verify(root):
    toy = np.random.default_rng(13174310).integers(-3, 4, (2048, 13, 6), dtype=np.int64)
    summary = dict(sizes=Counter(), ambiguity={}, negative_options=0, different_choices=0, value_changed=0,
                   scores={k: defaultdict(Counter) for k in ARMS},
                   decisions={k: Counter() for k in ARMS}, non_singleton={})
    graphs = {}
    for group in range(16):
        for kind in KINDS:
            replay(root, group, kind, toy, summary, graphs)
    summary['graph_records'] = len(graphs)
    return summary


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])), separators=(',', ':'), sort_keys=True))
