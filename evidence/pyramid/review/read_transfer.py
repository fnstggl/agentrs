"""Independent checks of the six-order exchange experiment from public archives."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

from joints.review.integer_read import Interpreter
from pyramid.review.read_terrain import raw, sha, sig, legal, check, truth
from pyramid.review.read_programs import recover, score, fused, shape
from pyramid.review.tree_bounds import tree, meter, recordings, price, pack

W = list(range(27))
CASES = [(g, k) for g in range(412900, 412908) for k in ('Flat', 'Flip', 'Tap', 'Drop', 'Carry')]
OLD = ('stars', 'library', 'wide')
TRIALS = ('intact', 'rotate', 'unrelated', 'restore')


def inputs(root, stage, locks):
    content = (Path(root)/(stage+'.json.gz')).read_bytes()
    locks[stage] = sha(content)
    v = json.loads(gzip.decompress(content))
    gap = 1000 if stage == 'messages' or stage.startswith('receiver-') else 0
    check([(row['g']-gap, row['k']) for row in v] == CASES, 'membership')
    return v


def payload(spec):
    if 'order' not in spec:
        return bytes(W)
    return bytes(d for block in tree(spec['order']) for triple in block for d in triple)


def restored(raw_program, p):
    """Undo the public role map on digit operands. Validate every normalized node."""
    check(sorted(p) == W, 'map')
    data = json.loads(raw_program)
    check(raw(data) == raw_program.encode(), 'canonical')
    inverse = {43+physical: 43+logical for logical, physical in enumerate(p)}
    for node in data['nodes']:
        if node[0] == 'combine':
            node[1:] = [inverse.get(v, v) for v in node[1:]]
    return recover(raw(data).decode())[0]


def predicted(s, x, reverse=0):
    kind = s['kind'].title()
    key = tree(s['order']) if 'order' in s else s.get('tap')
    return np.array([meter(kind, key, reverse, u) for u in x], np.uint8)


def wire(order):
    """One matrix of public D01 tokens per installation. Short rows end before padding."""
    return np.array([pack(u+[[0]*27]*(12-len(u))) for u in order]).T


def decode(program, data):
    vm = Interpreter(program)
    state = list(vm.initial)
    out = []
    for i, frame in enumerate(data):
        state, y = vm.step(frame, state)
        if i % 9 == 8:
            check(min(y) >= 0 and max(y) <= 7, 'output')
            out.append(y)
    results = np.array(out, np.uint8).T.copy()
    return results[:6, :4].copy(), results[6:], vm.cost


def sender(tape, fit, row, metrics):
    x, y = tape['x'], tape['y']
    z, flipped = truth(tape['g'], tape['k'])
    check(y == predicted(z, x, flipped).tolist(), 'source display')
    check(len(x) == len(y) == 32 and tape['sha'] == sig([x, y]) == fit['sha'], 'donor evidence')
    check(set(row['packets']) == {'16', '32'}, 'messages')
    control = {}
    for n, name in [(16, 'rival'), (32, 'rival-cold')]:
        a = fit['arms'][name]
        s, size = recover(a['raw'])
        check(sha(a['raw'].encode()) == a['sha'] and s == a['spec'], 'sender lock')
        check(size == tuple(a[k] for k in ('nodes', 'cells', 'units')), 'sender price')
        check(a['prefix'] == sig([x[:n], y[:n]]), 'donor prefix')
        check(a['cost'] == fused(a['fit'], a['emission']), 'donor fit')
        check(predicted(s, x[:n], flipped).tolist() == y[:n], 'donor compliance')
        packet = row['packets'][str(n)]
        msg = payload(s)
        check(packet == dict(data=msg.hex(), size=27, source=a['sha'], discovery=a['cost'],
                             cost=packet['cost'], purchase=price(n)), 'donor packet')
        check(price(n) == tape['prices'][str(n)], 'sender price')
        stats = metrics[str(n)]
        stats['purchase_actions'] += n*38
        stats['bytes'] += len(msg)
        stats['send_cpu'] += packet['cost']['cpu']
        stats['fit_cpu'] += a['cost']['cpu']
        stats['ineligible'] += int(not (legal(a['cost']) and legal(tape['cost'], 10)))
        legal(packet['cost'])
        control[n] = msg
    return control


def public_map(g):
    r = Random(g)
    while True:
        p = r.sample(W, 27)
        if all(j != k for j, k in enumerate(p)):
            return p


def stars(x, z):
    """Recover the six-order specialized decision directly from normalized responses."""
    codes = [c for c in range(32) if 1 <= min(c, 31-c) <= 13]
    bits = [[0]+[5 if c & (1 << j) else 3 for c in codes] for j in range(5)]
    common = [[[0]*27]*4, [[i]*27 for i in (1, 2, 3, 4)],
              [[2]+[3]*26, [4]+[3]*26]+bits[:2]]
    check(x[:3] == common and len(x) == 6, 'openers or detector')
    initial = z[2].tolist()
    if initial[0] == 3:
        r = Random(413803)
        pad = [[[r.randrange(8) for _ in W] for _ in range(4)] for _ in range(6)]
        check(x[3] == bits[2:]+[[3]*27] and x[4:] == pad[4:], 'tap purchases')
        b = initial[2:]+z[3, :3].tolist()
        code = sum((bit-3) << i for i, bit in enumerate(b))
        return dict(kind='tap', tap=codes.index(code)+1), dict(decision='identified', used=4)
    carry = initial[1] == 4
    targets = np.zeros((3, 4, 27), int)
    targets[:, :, 0] = -3
    for j in range(12):
        targets[j//4, j%4, j+1] = 3
    expected = np.diff(targets, axis=1, prepend=0) if carry else targets
    check(x[3:] == (expected+3).tolist(), 'coarse probes')
    yes = z[3:].astype(int)-3
    if carry:
        yes = np.cumsum(yes, axis=1)
    check(set(yes.ravel()) <= {-1, 0}, 'star replies')
    yes = [j for j, hit in enumerate(yes.ravel(), 1) if hit == 0]
    if len(yes) > 8:
        check(len(yes) == 12 and not carry, 'flat')
        return dict(kind='flat'), dict(decision='flat', used=6)
    a = [0]+yes+W[13:21-len(yes)]
    r = [j for j in W if j not in a]
    parts = [a, r[:9], r[9:]]
    pending = [[0, 8-len(yes), 14], [r[0], 8, 17]]
    for part in parts:
        pending.extend([[part[0], 2, 8], [part[3], 2, 5]])
    return (dict(kind='carry' if carry else 'drop', order=a+r),
            dict(decision='tree', used=6, missing=pending))


def buying(t, held):
    p = public_map(t['g'])
    src, bit = truth(t['g']-1000, t['k'])
    switched = dict(src)
    switched['kind'] = {'drop':'carry', 'carry':'drop'}.get(src['kind'], src['kind'])
    check(held['binding'] == p == t['binding'], 'recipient map')
    check(held['x'] == list(recordings(t['g'])), 'physical goals')
    check(t['prices'] == price(6) and len(t['log']) == 6, 'buyer cost')
    check(t['sha'] == sig([t['x'], t['y']]), 'paid evidence')
    for j, u in enumerate(t['x']):
        check(len(u) == 4 and sig([t['x'][:j], t['y'][:j], pack(u)]) == t['log'][j], 'order lock')
    def logical(row):
        x = np.asarray(row['x'])[:, :, p].tolist()
        check(predicted(switched, x, 1-bit).tolist() == row['y'], 'installed world')
        return x
    x = logical(t)
    goal = logical(held)
    check(t['y'][0][0] in (0, 7), 'sign')
    y = np.asarray(t['y'])
    z = 7-y if y[0, 0] else y
    spec, work = stars(x, z)
    check(spec['kind'] == switched['kind'] and spec.get('tap') == switched.get('tap'), 'identified law')
    legal(held['cost'])
    return x, z, goal, switched, spec, work


def select(x, z, s, details, fits, packet, incorrect):
    cold = fits['arms']
    check((s, details) == (cold['stars']['spec'], cold['stars']['work']), 'star')
    def error(v):
        return int(np.sum(predicted(v, x) != z))
    taps = [dict(kind='tap', tap=j) if j else dict(kind='flat') for j in W]
    losses = [error(m) for m in taps]
    opts = [taps[0], taps[min(W[1:], key=losses.__getitem__)]]
    opts.extend(dict(kind=k, order=W) for k in ('drop','carry'))
    natural = [error(m) for m in opts[2:]]
    for method in ('library', 'wide'):
        w = cold[method]['work']
        if method == 'wide':
            for k in ('drop', 'carry'):
                data = w[k]
                option = dict(kind=k, order=data['order'])
                check(data['loss'] == error(option), 'search candidates')
                u = data['trials']
                check(u == 851*80 and 0 <= data['noop'] <= 80*500 and 0 <= data['accepted'] <= u-data['noop']
                      and data['calls'] == u+80-data['noop'] and data['frames'] == 24*data['calls'], 'search bill')
                opts.append(option)
        check(w['flat_tap'] == losses and w['natural'] == natural, 'cold costs')
        check(w['starts'] == (80 if method == 'wide' else 0), 'restart')
        index = min(range(len(opts)), key=lambda j: error(opts[j]))
        check(w['index'] == index and w['errors'] == error(opts[index])
              and opts[index] == cold[method]['spec'], 'cold ranking')
    choice = min(OLD, key=lambda m: error(cold[m]['spec']))
    check(fits['cold'] == choice, 'tie')
    best = cold[choice]
    expected = {m: (cold[m]['spec'], fits['fee'], cold[m]['work']) for m in OLD}
    expected['none'] = expected['deleted'] = expected[choice]
    tags = set()
    for n, msg in packet.items():
        kinds = zip(TRIALS, (msg, msg[1:]+msg[:1], incorrect[n], msg))
        for label, token in kinds:
            name = f'{n}-{label}'
            tags.add(name)
            spec = dict(s, order=list(token)) if 'order' in s else s
            cost = fits['checks'][name]['cost']
            err = error(spec)
            take = err <= error(best['spec'])
            check(fits['checks'][name] == dict(packet=sha(token), adopt=take, error=err, cost=cost), 'admission')
            charge = fused(fits['fee'], cost)
            expected[name+'-always'] = (spec, charge, None)
            expected[name] = (spec, charge, None) if take else (best['spec'], charge, best['work'])
    check(set(fits['checks']) == tags and cold.keys() == expected.keys(), 'treatments')
    for m, (spec, charge, work) in expected.items():
        a = cold[m]
        valid = {k: v for k, v in a.items() if k not in ('raw', 'sha')}
        expected_arm = dict(spec=spec, cost=charge, wrong=error(spec))
        if work is not None:
            expected_arm['work'] = work
        check(raw(valid) == raw(expected_arm), 'selected spec or bill')


def overlap(a, b):
    if 'order' not in a or 'order' not in b:
        return [0, 0]
    def split(s, k):
        return {frozenset(s['order'][i:i+k]) for i in range(0, 27, k)}
    return [len(split(a, k) & split(b, k)) for k in (3, 9)]


def replay(t, held, f, result, x, y, goal, stats):
    check(f['sha'] == result['sha'] == t['sha'] and result['arms'].keys() == f['arms'].keys(), 'deployment')
    programs = {}
    data = wire(t['x']+held['x'])
    for m, a in f['arms'].items():
        h = sha(a['raw'].encode())
        check(h == a['sha'], 'deployment digest')
        if h not in programs:
            spec = restored(a['raw'], t['binding'])
            paid, fresh, bill = decode(a['raw'], data)
            check(np.array_equal(paid, predicted(spec, x)) and np.array_equal(fresh, predicted(spec, goal)),
                  'physical D01 or logical assignment')
            programs[h] = (spec, paid, fresh)
            stats['vm_executions'] += 1
            for label in ('charge', 'bytes', 'cells', 'nodes'):
                stats['max_'+label] = max(stats['max_'+label], bill[label])
        spec, paid, fresh = programs[h]
        check(a['spec'] == spec and a['wrong'] == int((paid != y).sum()), 'binding or rank loss')
        ok = legal(a['cost']) and legal(t['cost'], 10)
        actual = score(paid, np.asarray(t['y']), fresh, np.asarray(held['y']), ok, h)
        v = result['arms'][m]
        check(raw(actual) == raw({k:q for k, q in v.items() if k != 'cost'}), 'score')
        legal(v['cost'])
        stats['deployments'] += 1
        stats['over_cap'] += int(not ok)
        stats['peak_kib'] = max(stats['peak_kib'], a['cost']['kib'], t['cost']['kib'])
        stats['max_fit_cpu'] = max(stats['max_fit_cpu'], a['cost']['cpu'])
    check(result['execution'].keys() == programs.keys(), 'execution identity')
    for cost in result['execution'].values():
        legal(cost)
    for a, b in [('none', 'deleted')]+[(n+'-intact'+s, n+'-restore'+s) for n in ('16', '32')
                                       for s in ('', '-always')]:
        def without_cost(m):
            return {k:v for k,v in result['arms'][m].items() if k != 'cost'}
        check(without_cost(a) == without_cost(b), 'restore')


def audit(root):
    locks = {}
    metrics = {k: Counter() for k in ('16','32')}
    p = [sender(t, f, m, metrics) for t,f,m in zip(*[inputs(root, name, locks)
         for name in ('tapes-rival', 'simple-rival', 'messages')])]
    stats = Counter()
    per_law = defaultdict(lambda: defaultdict(Counter))
    units = []
    for i, (t, held, f, r) in enumerate(zip(*[inputs(root, name, locks)
             for name in ('receiver-orders', 'receiver-goals', 'receiver-fit', 'receiver-results')])):
        data = buying(t, held)
        x, z, goal, case, s, work = data
        select(x, z, s, work, f, p[i], p[5*((i//5)^1)+i%5])
        replay(t, held, f, r, x, z, goal, stats)
        stats['buyer_cpu'] += t['cost']['cpu']
        stats['max_buyer_cpu'] = max(stats['max_buyer_cpu'], t['cost']['cpu'])
        stats['receiver_actions'] += t['prices']['actions']
        stats['shared_fit_cpu'] += f['fee']['cpu']
        stats['trial_cpu'] += sum(d['cost']['cpu'] for d in f['checks'].values())
        grades = r['arms']
        base = grades['none']['hits']
        high = max(grades[m]['hits'] for m in OLD)
        for m, d in grades.items():
            v = per_law[t['k']][m]
            v['hits'] += d['hits']
            v['paid_wrong'] += d['paid_wrong']
            v['service'] += int(d['q'] >= .95)
            v['gain'] += int(d['hits'] > base)
            v['harm'] += int(d['hits'] < base)
            v['above_best_cold'] += int(d['hits'] > high)
            v['shape'] += int(shape(f['arms'][m]['spec']) == shape(case))
            if m in f['checks']:
                v['adopt'] += int(f['checks'][m]['adopt'])
            if 'order' in case:
                a, b = overlap(f['arms'][m]['spec'], case)
                v['triples'] += a
                v['blocks'] += b
        if 'order' in case:
            units.append(dict(g=t['g'], donor=t['k'], recipient=case['kind'], cold=f['cold'], baseline=base,
                              best_cold=high, trials=[[m, a['error'], a['adopt'], grades[m]['hits'],
                              grades[m+'-always']['hits'], *overlap(f['arms'][m+'-always']['spec'], case)]
                              for m,a in f['checks'].items() if not m.endswith('restore')]))
    return dict(inputs=locks, stats=stats, donor=metrics, by_donor_law=per_law, structural=units)


if __name__ == '__main__':
    print(raw(audit(sys.argv[1] if len(sys.argv)>1 else 'pyramid')).decode())
