"""Replay the first sixteen recorded words using only the public source.

Run python -B -m lab.refine_replay panel0.jsonl. Input can contain the whole
run. The replay receives no post-16 rows, task identity or host oracle.
Recorded forecasts are assertions to check after each query, never inputs to
the solver. Only qualifying experimental contradictions earn split credit.
"""
from collections import Counter
from random import Random
from time import process_time_ns
import hashlib
import json
import sys
from .refine import solve, query
from .stream_synth import initial


def check(ok, why):
    if not ok:
        raise ValueError(why)


def encode(obj):
    return json.dumps(obj, separators=(',', ':'))


def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def state(g, word):
    s = 0
    for a in word:
        s = g[s][a]
    return s


def trace(model, w):
    g, labels = model
    s = 0
    out = [labels[0]]
    for a in w:
        s = g[s][a]
        out.append(labels[s])
    return out


def source_from_prefix(table, first):
    # The public prefix visits every source state. Recover display values
    # directly so no target, task family, or generator import is needed.
    seen = {}
    for w, y in first:
        for i, label in enumerate(y):
            s = state(table, w[:i])
            check(seen.setdefault(s, label) == label, 'ambiguous commissioning')
    check(len(seen) == len(table), 'incomplete commissioning')
    return dict(graph=table, labels=[seen[i] for i in range(len(table))])


def replay(seed, source, first, later, expected, exported):
    start = process_time_ns()
    data = [(tuple(w), y) for w, y in first]
    check(len(data) == len(expected) == 8, 'bad episode length')
    b, root = initial(source_from_prefix(source, data), data)
    work = Counter()
    models, failed, consistent, aliases = [], [], [], []
    for j in range(9):
        before = work['failed']
        panel = solve(b, root, data[8:], work, j < 8)
        m = panel[0][0]
        models.append(m)
        failed.append(work['failed'] != before)
        consistent.append(not failed[-1] and all(trace(m, x) == y for x, y in data))
        if j == 8:
            break
        key = f'c/{seed}/{j}'
        w, event = query(panel, data, Random(key), work)
        actual = expected[j]
        check(fingerprint(data) == actual['prior'], 'incorrect evidence digest')
        check(json.loads(encode(event)) == {k:v for k,v in actual.items() if k != 'refuted'},
              'different forecasts or interventions')
        # Reconstruct the sampled set and directly re-execute every forecast.
        pool = [z for z, _ in panel]
        if len(pool) > 48:
            pool = pool[:24] + Random(key).sample(pool[24:], 24)
        check(fingerprint(pool) == actual['pool'], 'population mismatch')
        check([trace(z,w) for z in pool] == actual['forecasts'], 'bad prediction')
        if event['aliases'] is not None:
            u, v, t, lamp, rival = event['aliases']
            k = len(v+t)
            check(t and u != v and w[:k] == v+t, 'not a paired test')
            check(state(m[0], u) == state(m[0], v), 'histories already separate')
            check(any(x[:len(u+t)] == u+t and y[len(u+t)] == lamp for x,y in data),
                  'no prior observation for control input')
            predicted = actual['forecasts'][0][k]
            alternate = [z for z in pool[1:] if trace(z, v+t)[-1] == rival]
            check(rival != lamp and alternate, 'no contrary prediction')
            valid = (consistent[j] and predicted == lamp and
                     any(all(trace(z,x) == y for x,y in data) for z in alternate))
            fresh = not any(x[:k] == v+t for x,y in data)
        # Only now obtain the next recorded observation.
        x, y = next(later)
        check(w == tuple(x) and len(y) == len(w)+1, 'wrong purchase')
        if event['aliases'] is not None:
            check(actual['refuted'] == (lamp != y[k]), 'wrong refutation')
            aliases.append(dict(step=j+1, u=u, v=v, t=t, control=lamp, predicted=predicted,
                alternate=rival, observed=y[k], same_state=state(m[0],u), valid=valid,
                fresh=fresh, refuted=valid and fresh and lamp != y[k]))
        data.append((w, y))
    check(models[-1][0] == exported, 'wrong final graph')
    for a in aliases:
        u, v = a['u'], a['v']
        for name, i in [('next', a['step']), ('final', 8)]:
            g = models[i][0]
            a[name+'_states'] = [state(g,u), state(g,v)]
            a['split_'+name] = a['refuted'] and consistent[i] and state(g,u) != state(g,v)
        a['split_both'] = a['split_next'] and a['split_final']
    # Prefer successful causal witnesses. Minimize total evidence length
    # among those actually tested. A null witness means no valid refutation.
    witness = min((a for a in aliases if a['refuted']),
                  key=lambda a: (not a['split_both'], not a['split_final'],
                                 len(a['u'])+len(a['v'])+2*len(a['t']), a['step']),
                  default=None)
    counts = {k:sum(a[k] for a in aliases)
              for k in ('refuted','split_next','split_final','split_both')}
    return dict(seed=seed, aliases=len(aliases), invalid=sum(not a['valid'] for a in aliases),
                fallback_aliases=sum(failed[a['step']-1] for a in aliases),
                raw_refuted=sum(a['control'] != a['observed'] for a in aliases),
                alternate_hits=sum(a['refuted'] and a['alternate']==a['observed'] for a in aliases),
                witness=witness, states=[len(m[0]) for m in models], failed=failed,
                consistent=consistent, events=aliases, cpu_ns=process_time_ns()-start, **counts)


def audit(r):
    answer = replay(r['seed'], r['graphs']['source'], r['data'][:8],
                    iter(r['data'][8:16]), r['events'], r['graphs']['live'])
    answer['kind'] = r['kind']
    return answer


if __name__ == '__main__':
    with open(sys.argv[1]) as inp:
        for line in inp:
            rec = json.loads(line)
            if 'seed' in rec:
                print(encode(audit(rec)), flush=True)
