"""Select and intervene on physical computations using paid accuracy contrasts."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from lab.exchange import compile_edit
from lab.linkage import decode, evaluate, llr
from lab.link_value import offers, choose, forecast, example_features
from work.route import canonical, digest, commit_once
from .trial import verify_pool, goals, logistic, check, mark, now, since
from .source import KINDS

ARMS = {'zero': (0, 'full'), 'after100': (100, 'full'), 'after1000': (1000, 'full'),
        'live': (10000, 'full'), 'greedy': (10000, 'full'), 'single': (10000, 'single'),
        'shifted': (10000, 'shifted')}


def practice(src):
    records = []
    commitments = []
    data = {0: None}
    for j in range(500):
        block = json.loads((src/'forced'/f'{j}.json').read_bytes())[0]
        check([z['i'] for z in block] == list(range(20*j, 20*j+20)))
        commitments.append(digest(canonical(block)))
        for row in block:
            if row['selected']:
                basics = [{k: m[k] for k in ['id', 'odds', 'conflict', 'law', 'flags']}
                          for m in row['selected']]
                check(digest(canonical(basics)) == row['before'])
            records.extend(row['selected'])
        n = (j+1)*20
        if n in (100, 1000, 10000):
            data[n] = (example_features(records), np.array([m['net'] for m in records]),
                       np.array([m['shifted'] for m in records]))
    return data, commitments


def lock(pool, paid, pivot, memory):
    moves, count = offers(pivot, pool, paid)
    body = dict(offers=moves, eligible=count, pivot=pivot, paid=digest(canonical(paid)), arms={})
    cost = {}
    for arm, (n, policy) in ARMS.items():
        t = now()
        utility = forecast(memory[n], moves, policy)
        edits, v = choose(moves, utility, greedy=arm == 'greedy')
        vm = compile_edit(pivot, edits)
        raw = vm.dump().encode()
        body['arms'][arm] = dict(choices=edits, gain=v, values=utility.tolist(),
                                 nodes=len(vm.ops), bytes=len(raw), raw=digest(raw))
        cost[arm] = since(t)
    # Reconstitute the estimate on the same demonstrations in reversed order.
    x = memory[10000]
    cold = forecast(tuple(a[::-1].copy() for a in x), moves)
    edits, value = choose(moves, cold)
    live = body['arms']['live']
    check(edits == live['choices'] and abs(value-live['gain']) < 1.e-10)
    body['reversed'] = digest(compile_edit(pivot, edits).dump().encode())
    check(live['raw'] == body['reversed'])
    return body, cost


def run_case(folder, g, k, history):
    tape = json.loads((folder/'base'/f'{g}-{k}-active.json').read_bytes())[0]
    result, costs = {}, {}
    start = now()
    for n in ('16', '32'):
        original = tape['locks'][n]['graphs']['em']
        record, cost = lock(tape['pool'], tape['paid'][:int(n)], original['spec'], history)
        check(record['arms']['zero']['raw'] == original['key'])
        result[n], costs[n] = record, cost
    costs['both'] = since(start)
    t = now()
    world = verify_pool(g, k, tape)
    x, y = goals(world, g)
    x, y = np.asarray(x), np.asarray(y)
    true = logistic(llr(world[:3], x))
    for n, record in result.items():
        base = record['pivot']
        def measure(choices):
            vm = compile_edit(base, choices)
            raw = vm.dump()
            guesses = evaluate(raw, x)
            outcomes = {}
            for cap in (16, 32):
                if cap >= int(n):
                    code = decode(tape['paid'][:cap])[-1]
                    outcomes[str(cap)] = mark(guesses, code, y, true)
            return dict(raw=digest(raw.encode()), scores=outcomes)
        for a in record['arms'].values():
            moves = a['choices']
            initial = measure(moves)
            check(a['raw'] == initial['raw'])
            a['scores'] = initial['scores']
            a['cuts'] = [measure(moves[:i]+moves[i+1:]) for i in range(len(moves))]
            check(measure([])['raw'] == record['arms']['zero']['raw'])
            check(measure(moves) == initial)
    costs['assess'] = since(t)
    costs['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result, costs


def run(path):
    t = now()
    data, keys = practice(path)
    folder = path/'values'
    folder.mkdir(exist_ok=True)
    if not (folder/'setup').exists():
        commit_once(folder/'setup', canonical(since(t)))
    files = ['reconcile/'+n+'.py' for n in ('value', 'forced', 'source', 'trial')]
    files += ['lab/'+n+'.py' for n in ('link_value', 'exchange', 'linkage', 'graph', 'integer_batch')]
    commit_once(folder/'key', canonical(dict(blocks=keys, counts={str(k): len(v[0]) if v else 0
                                                                  for k, v in data.items()},
                base=digest((path/'base/active.key').read_bytes()),
                source={f:digest(Path(f).read_bytes()) for f in files})))
    for g in range(16):
        for k in KINDS:
            f = folder/f'{g}-{k}.json'
            if not f.exists():
                commit_once(f, canonical(run_case(path, g, k, data)))
        print(g, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
