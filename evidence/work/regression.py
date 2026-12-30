"""Live vs recorded replay, and evaluator-side collision certificates. Run in evidence/."""
import hashlib
import json
import time
from collections import Counter, defaultdict, deque
from itertools import product
from pathlib import Path
from unittest.mock import patch

from lab.constrained_merge import compact
from lab.merge_transducer import learn, compile_table, predict
from lab.graph import Program, check
from residuals import within
from residuals.check import answer, samples
from residuals.proof import compare
from residuals.uniqueness import separate, identify


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def load(path):
    return list(map(json.loads, Path(path + '.jsonl').read_text().splitlines()))


def recover():
    expected = {(s, tuple(w)) for s in range(572080, 572096) for w in within.KINDS}
    def read(name):
        rows = load(name)
        keyed = {(r['seed'], tuple(r['w'])): r for r in rows}
        check(len(rows) == len(keyed) and set(keyed) == expected)
        return keyed

    g, c, u = [read('residuals/' + k) for k in ('ordinary', 'constrained', 'unique')]
    out = {}
    for arm in ('passive', 'live', 'full'):
        counts = [0, 0, 0]
        for key in expected:
            if key[1] == (1, 0, 0):
                continue
            a, b, z = (d[key][arm] for d in (g, c, u))
            check(b['states'] == z['st'] and b['witness'] != 'cap')
            check(not z['censored'] and z['closed'] != bool(z['alt']))
            counts[0] += a['witness'] is None
            counts[1] += b['witness'] is None
            counts[2] += bool(z['alt'])
        out[arm] = counts
    return out


def repeat_cold():
    # Re-solve from actual words. Never update the historical logs.
    from residuals.constrained import read
    for src, old, cert in zip(load('residuals/main'), load('residuals/constrained'),
                              load('residuals/unique'), strict=True):
        d = read(src)
        passive = list(samples(d['seed'], d['w'], 32, 24))
        active = passive[:]
        for j, p in enumerate(src['probes'], 12):
            if p:
                x = p[0] + passive[j][0][len(p[0]):]
                active[j] = x, answer(x, d['w'])
        for arm, data in zip(('passive', 'live', 'full'), (passive[:16], active[:16], active)):
            for r in (d, old):
                r[arm].pop('cpu')
            check(identify(data) == cert[arm])
        check(d == old)
    return recover()


def audit():
    src = load('residuals/main')[0]
    weights = src['weights']
    base = list(samples(src['seed'], weights, 32, 24))
    ops = json.loads(Path('counts2/fresh/192860_parity.json').read_text())['acquired']
    transcript = []
    def host(x):
        y = answer(x, weights)
        transcript.append((x, y))
        return y

    def run(port):
        search, probe = within.infer, within.unobserved
        data = base[:12]
        rows = []
        bills = []

        def traced(*args, **kwargs):
            m, bill = search(*args, **kwargs)
            bills.append(dict(bill))
            return m, bill

        def observe(model, past, proposal=None):
            raw = within.emit(model)
            vm = Program.load(raw)
            predictions = [vm.run(list(w)) for w in product(range(8), repeat=3)]
            event = dict(n=len(past), graph=digest(raw), state=digest(json.dumps([model, past])),
                         deployed=digest(json.dumps(predictions)), searches=len(bills),
                         classes=[digest(raw)], forecast=None)
            if proposal:
                word, guesses, loc, alt = proposal
                event.update(forecast=[word, guesses, loc])
                event['classes'].append(digest(within.emit(alt)))
                check(guesses[0] != guesses[1])
            rows.append(event)

        def before(model, past):
            p = probe(model, past)
            observe(model, past, p)
            return p

        # Intercept calls for observation only, without reimplementing the update.
        start = time.process_time_ns()
        with patch.object(within, 'unobserved', before), patch.object(within, 'infer', traced):
            m, log, costs = within.learner(ops[:], data, [x for x, _ in base[12:16]], port)
        observe(m, data)
        check(costs == bills)
        return rows, costs, log, within.emit(m), data, time.process_time_ns() - start

    live = run(host)
    tape = iter(json.loads(json.dumps(transcript)))
    def replay(x):
        expected, reply = next(tape)
        check(expected == x)
        return reply

    cold = run(replay)
    check(next(tape, None) is None and len(transcript) == 4)
    for j, (a, b) in enumerate(zip(live[0], cold[0], strict=True)):
        if a != b:
            raise ValueError(f'first divergence at {12+j}')
    check(live[:-1] == cold[:-1])
    rows, bills, log, raw, data, cpu = live
    check(log == src['probes'] and bills == src['cost'] and digest(raw) == src['arms']['live']['sha'])
    fits = [within.fresh(raw, d) for d in (data, data + base[16:])]
    check(fits == src['refit'])
    return dict(seed=src['seed'], prefixes=rows, search=bills, paid=transcript, prior=ops,
                instrumented_cpu_ns=[cpu, cold[-1]], refit=fits, exact=compare(raw, weights)[0] is None)


def collision():
    src = load('residuals/ordinary')[0]
    w = src['w']
    data = list(samples(src['seed'], w, 16, 24))
    table, bill = learn(data, 8)
    raw = compile_table(table)
    check(compare(raw, w)[0] == src['passive']['witness'])
    vm = Program.load(raw)
    # BFS gives a shortest history per reachable pair. Include the current input
    # in the key: the VM has a Mealy readout, unlike the older D06 Moore head.
    paths = {(vm.initial, 0): []}
    q = deque(paths)
    cells = defaultdict(list)
    errors = 0
    while q:
        s, carry = q.popleft()
        h = paths[s, carry]
        for x in range(8):
            t, y = vm.step(s, x)
            total = carry + sum(v for i, v in enumerate(w) if x >> i & 1)
            check(answer(h + [x], w)[-1] == total % 2)
            cells[s, x].append((h, total % 2, y, carry))
            errors += y != total % 2
            pair = t, total // 2
            if pair not in paths:
                paths[pair] = h + [x]
                q.append(pair)
    def floor(groups):
        return sum(len(g) - max(Counter(v[1] for v in g).values()) for g in groups)
    bad = [(len(a[0])+len(b[0]), s, x, a, b) for (s, x), g in cells.items()
           for a in g for b in g if a[1] != b[1]]
    _, s, x, a, b = min(bad)
    replies = [vm.run(h + [x])[-1] for h in (a[0], b[0])]
    check(replies[0] == replies[1] and errors >= floor(cells.values()) > 0)
    split = defaultdict(list)
    for key, group in cells.items():
        for v in group:
            split[key, v[3]].append(v)

    # Produce both actual minimum-state tables, not just a flag of disagreement.
    first, work = compact(data, 8)
    def other(labels, edges, n):
        t = [[(labels.get((i,j),0), edges.get((i,j),0)) for j in range(8)] for i in range(n)]
        return separate(first, t) is not None
    second, effort = compact(data, 8, len(first), 50000, other)
    check(second and not effort['censored'] and not work['censored'])
    sep = separate(first, second)
    check(all(predict(t, u) == y for t in (first, second) for u, y in data))
    return dict(seed=src['seed'], w=w, greedy=table, work=bill, z=[s,x], histories=[a[0], b[0]],
                required=[a[1], b[1]], deployed=replies, errors=errors, n=8*len(paths),
                floor=floor(cells.values()), split_floor=floor(split.values()), split=[a[3], b[3]],
                compatible=[first, second], future=sep, forecasts=[predict(t, sep) for t in (first, second)])


if __name__ == '__main__':
    import sys
    print(json.dumps(dict(recovery=repeat_cold() if '--solve' in sys.argv else recover(),
                          replay=audit(), witness=collision()), sort_keys=True))
