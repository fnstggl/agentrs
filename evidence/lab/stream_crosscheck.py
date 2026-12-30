"""Independent backward count and historical replay on public G2 parser records.
Run python -B -m lab.stream_crosscheck <directory of decoded panel{0..7}.jsonl>.
If present, compare scores{0..7}.jsonl. Never write files or invoke the graders.
"""
from pathlib import Path
from collections import defaultdict
import sys
import json
import numpy as np
from .worlds.stream_edit import device, commissioning


def check(ok, why):
    if not ok:
        raise ValueError(why)


def count(g, data, target):
    # Tally observations at each address, including the reset.
    votes = np.zeros((len(g), 4), dtype=np.int64)
    for w, y in data:
        i = 0
        votes[0, y[0]] += 1
        for a, b in zip(w, y[1:], strict=True):
            i = g[i][a]
            votes[i, b] += 1
    misses = int(votes.sum() - votes.max(axis=1).sum())
    match = votes.argmax(axis=1)[:, None] == np.asarray(target['labels'])[None, :]
    # Backwards substitution over all joint states, including the unreachable.
    left, right = np.asarray(g)[:, None, :], np.asarray(target['graph'])[None, :, :]
    hits = match.astype(np.int64)
    for _ in range(14):
        hits = hits[left, right].sum(axis=2)
    # Repeatedly remove any pair having an incompatible successor.
    while True:
        other = match & match[left, right].all(axis=2)
        if np.array_equal(other, match):
            break
        match = other
    return [int(hits[0, 0]) / 4**14, bool(match[0, 0]), misses]


def reproduce(base, row, weights):
    # The existing solver sees exactly the eight commissioning words, practice
    # weights, seed and source. Offer recorded replies sequentially, only when
    # it asks the exact recorded question. Never send labels 17..32.
    from .stream_session import run
    data = row['data']
    prefix = [(tuple(x), y) for x, y in data[:8]]
    unseen = iter(data[8:16])

    def ask(w):
        x, y = next(unseen)
        check(list(w) == x, 'unexpected purchase')
        return y

    graph, rows, bill, events, winner = run(base, prefix, ask, row['seed'], weights)
    check(next(unseen, None) is None, 'missing purchase')
    check(graph == row['graphs']['live'], 'wrong replay graph')
    check(json.loads(json.dumps([events, winner, rows])) ==
          [row['events'], row['winner'], data[:16]], 'forecast, graph, or evidence mismatch')
    check(all(v == row['bill']['live'][k] for k, v in bill.items() if k != 'cpu_ns'),
          'non-timing work changed')


def inspect(row):
    seed, kind = row['seed'], row['kind']
    base, target = device(seed, kind)
    data = row['data']
    check(len(data) == 32 and [tuple(w) for w, _ in data[:8]] == commissioning(seed), 'input')
    for w, y in data:
        v = 0
        expected = [target['labels'][v]]
        for a in w:
            v = target['graph'][v][a]
            expected.append(target['labels'][v])
        check(y == expected, 'output')
    graphs = row['graphs']
    edited = [list(x) for x in base['graph']]
    for op, i, a, *args in row['tokens']:
        if op == 'state':
            edited[i][a] = len(edited)
            edited.append(args[1:5])
        else:
            check(op == 'edge', 'unknown edit')
            edited[i][a] = args[0]
    check(graphs['live'] == graphs['chronological'] == graphs['restored'] == edited, 'restore')
    if row['edge'] is not None:
        i, a, old, new = row['edge']
        check(edited[i][a] == old != new == base['graph'][i][a], 'cut edge')
        edited[i][a] = new
    check(edited == graphs['cut'], 'changed other edges')
    results = {name: {str(n): count(graphs[name], data[:n], target) for n in (16, 32)}
               for name in ('live', 'source', 'library', 'wide', 'batch', 'timed', 'cut')}
    results['batch32'] = {'32': count(row['late']['batch32'], data, target)}
    return base, results, 'depth2' if kind == 'nest' and len(target['graph']) > 6 else kind


def crosscheck(folder):
    groups = defaultdict(lambda: defaultdict(list))
    examples = []
    compared = 0
    for h in range(8):
        lines = (folder / f'panel{h}.jsonl').read_text().splitlines()
        check(len(lines) == 66, 'incomplete history')
        head = json.loads(lines[0])
        check(head['history'] == h, 'history mismatch')
        path = folder / f'scores{h}.jsonl'
        scores = list(map(json.loads, path.read_text().splitlines())) if path.exists() else []
        check(not path.exists() or len(scores) == 64, 'incomplete scores')
        covered = set()
        for j, line in enumerate(lines[1:-1]):
            r = json.loads(line)
            check((r['seed'], r['kind']) == (12000000+100*h+j//4,
                  ('escape', 'nest', 'keep', 'relabel')[j%4]), 'unexpected recipient')
            if r['kind'] not in ('escape', 'nest'):
                continue
            b, results, k = inspect(r)
            target = k if k not in covered else ('depth2_exact' if k == 'depth2' and
                     results['live']['16'][1] and not results['library']['16'][1] else k)
            if target in ('escape', 'depth2', 'depth2_exact') and target not in covered:
                reproduce(b, r, head['live']['weights'])
                covered.add(target)
                if k == 'depth2' and results['live']['16'][1]:
                    covered.add('depth2_exact')
                examples.append([h, r['seed'], k])
            if r['kind'] == 'escape':
                twin = (r['data'][:8], r['data'][8][0], r['events'][:1])
            else:
                check(twin == (r['data'][:8], r['data'][8][0], r['events'][:1]), 'twin leak')
            for arm, by_n in results.items():
                for n, stats in by_n.items():
                    if scores:
                        check(stats[:2] == scores[j]['scores'][arm][n], 'score mismatch')
                        compared += 1
                    groups[k][arm + n].append(stats)
                    if k in ('nest', 'depth2'):
                        groups['combined_nest'][arm + n].append(stats)
        check(covered >= {'escape', 'depth2'}, 'missing stratum')
    out = {}
    for group, arms in groups.items():
        out[group] = {}
        for name, vals in arms.items():
            out[group][name] = dict(n=len(vals), accuracy=sum(v[0] for v in vals)/len(vals),
                                    exact=sum(v[1] for v in vals), fit=sum(v[2]==0 for v in vals))
    return dict(replays=examples, score_pairs_checked=compared, groups=out)


if __name__ == '__main__':
    print(json.dumps(crosscheck(Path(sys.argv[1])), indent=2))
