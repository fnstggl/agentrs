"""Anonymous one-term transfer on new aggregate panels. See portable.md."""
from argparse import ArgumentParser
import base64
from collections import Counter
from itertools import permutations
import json
import lzma
from pathlib import Path
from random import Random
from time import process_time as cpu
import numpy as np
from aggregate import plant
from lab import indicator as api
from lab.graph import check
from lab.mixture import signals
from work.route import canonical, digest

PLAN = 'c1bb3ceb5f4ccb8b10f6078622c7a1d1837b038ea5422a7f90f4fcb512f7ff3e'
LAWS = ('select', 'store', 'plain')
METHODS = ('live', 'gaussian')
ARMS = ('intact', 'deleted', 'none', 'wrong', 'sham', 'restored',
        'misleading', 'irrelevant', 'mixed')
CAPS = ('16', '32')
SLOTS = ('x0', 'x1', 'x2')
TRIPLES = tuple(permutations(range(12), 3))
SAMPLE = frozenset(Random(43217).sample(range(1320), 660))
FORMS = {'select': b'if(x1,x0,x2)', 'store': b'and(x2,latch(0,x1,x0))'}
OP = {s: k for k, s in FORMS.items()}


def sha(x):
    return digest(canonical(x))


def export(terms):
    return next((FORMS[k] for k, *_ in terms if k != 'plain'), b'')


def plug(triple, action):
    # A sham alpha-renames occurrences and bindings together.
    names = SLOTS[::-1] if action == 'sham' else SLOTS
    sockets = dict(zip(names, triple, strict=True))
    use = names[::-1] if action == 'wrong' else names
    return tuple(sockets[j] for j in use)


def bind(payload, action, prefix):
    """Only these arguments vary. No source, recipient ID, future rows, goals or law."""
    check(type(payload) is bytes and (not payload or payload in OP))
    check(action in ('direct', 'deleted', 'sham', 'wrong', 'mixed') and len(prefix) == 16)
    check(action != 'mixed' or not payload)
    y, _ = api.normalize(prefix)
    terms = api.raw_flags()
    if not payload and action != 'mixed':
        return terms, dict(attempts=0)
    flags, select, store = signals([w for w, _ in prefix])
    if action == 'mixed':
        family = ['select' if j in SAMPLE else 'store' for j in range(1320)]
        columns = np.where(np.array(family) == 'select', select, store)
    else:
        family = [OP[payload]] * 1320
        columns = select if OP[payload] == 'select' else store
    designs = np.empty((1320, 16, 13))
    designs[:, :, :12] = flags
    designs[:, :, -1] = columns.T
    w = api.ridge(designs, y)
    pred = np.einsum('ijk,ik->ij', designs, w)
    sse = np.round(np.square(pred - y).sum(axis=1), 10)
    check(np.isfinite(sse).all())
    i = int(sse.argmin())
    trace = dict(attempts=len(designs), choice=i, minimum=float(sse[i]),
                 ties=int(np.sum(sse == sse[i])))
    if action != 'deleted':
        terms += ((family[i], *plug(TRIPLES[i], action)),)
    return terms, trace


def sources(read):
    """Audit archive records separately. The binder accepts only exported bytes."""
    training = read('live/run.json')
    lock = read('live/lock')
    check(len(training) == 500 and lock[1] == sha(read('practice/index')))
    costs = dict(practice_calls=500*20*64, practice_cpu_fit=sum(x['cpu'] for x in training),
                 training_key=training[-1]['key'], donor_early_calls=48*16,
                 donor_full_calls=48*32, donor_cpu_full_acquisition=0., donor={})
    sources = {}
    for method in METHODS:
        key = read('transfer/' + method + '.key')
        check(key['net'] == (training[-1]['key'] if method == 'live' else None))
        costs['donor'][method] = dict(source_key=sha(key), early_cpu=0., evaluated=0, early_bytes=0)
    for g in range(16):
        group = {}
        for law in LAWS:
            tape, acq_cost = read(f'obs/{g}-{law}-integrated.json')
            costs['donor_cpu_full_acquisition'] += acq_cost[0]
            rows = tape['rows']
            check(len(rows) == 32 and rows[0][1] in (0, 8))
            item = dict(prefix=sha(rows[:16]), first=rows[0][1])
            for method in METHODS:
                row, cost = read(f'transfer/{g}-{law}-{method}.json')
                check(row['paid'] == sha(rows))
                early = row['16']
                raw = api.assemble(early['terms']).dump().encode()
                check(digest(raw) == early['raw'] and len(raw) == early['size'])
                check(len(early['edits']) == 20)
                c = costs['donor'][method]
                c['early_cpu'] += cost['early']
                c['evaluated'] += 2652 * 20  # all scores, including excluded positions
                c['early_bytes'] += len(raw)
                item[method] = dict(raw=early['raw'], payload=export(early['terms']).decode())
            group[law] = item
        check(len({v['first'] for v in group.values()}) == 1)
        sources[str(g)] = group
    return sources, costs


def words(seed, n, length):
    rng = Random(seed)
    return tuple(tuple(rng.randrange(4096) for _ in range(length)) for _ in range(n))


def fixture(g, law, donor_open):
    """Evaluator-only reset system. The changed coding opposes the donor opening."""
    names = Random(3185200+g).sample(range(12), 12)
    wiring = plant.systems(400000+g)[law][1]
    assignment = tuple(tuple(names[j] for j in triple) for triple in wiring)
    return law, assignment, int(donor_open == 0)


def ports(group, method, law):
    k, j = (v for v in LAWS if v != law)
    def get(source):
        return group[source][method]['payload'].encode()
    for arm in ARMS:
        if arm == 'mixed':
            yield arm, b'', 'mixed'
        elif arm == 'none':
            yield arm, b'', 'direct'
        elif arm in ('misleading', 'irrelevant'):
            yield arm, get(k if arm == 'misleading' else j), 'direct'
        else:
            yield arm, get(law), 'direct' if arm in ('intact', 'restored') else arm


def cold(raw, k, rows):
    weights, flip = api.refit(raw, k, rows)
    return dict(w=weights.tolist(), flip=flip)


def digits(x):
    return ''.join(map(str, x))


def trial(g, law, group):
    system = fixture(g, law, group[law]['first'])
    submit, paid = plant.environment(system)
    queries = plant.OPEN + ((0, 0, 0, 1365), (0, 0, 4095, 1365)) + words(3285200+g, 28, 4)
    for q in queries[:16]:
        submit(q)
    prefix = tuple(paid)
    commits, cpu_log, bodies = {}, {}, {}
    for method in METHODS:
        decisions = commits[method] = {}
        costs = cpu_log[method] = {}
        for arm, payload, action in ports(group, method, law):
            start = cpu()
            terms, trace = bind(payload, action, prefix)
            vm = api.assemble(terms)
            raw = bodies[method, arm] = vm.dump()
            t = cpu()
            decisions[arm] = dict(payload=payload.decode(), trace=trace, terms=terms,
                                  raw=digest(raw.encode()), size=len(raw.encode()), nodes=len(vm.ops),
                                  cells=len(vm.initial), early=cold(raw, len(terms), prefix))
            costs[arm] = dict(bind_compile=t-start, fit16=cpu()-t)
        for arm in ('sham', 'restored'):
            check(decisions['intact'] == decisions[arm])
            check(bodies[method, 'intact'] == bodies[method, arm])
        check(bodies[method, 'deleted'] == bodies[method, 'none'])
    seal = sha([prefix, commits])
    for q in queries[16:]:
        submit(q)
    late = {}
    for method in METHODS:
        late[method] = {}
        for arm, item in commits[method].items():
            start = cpu()
            late[method][arm] = cold(bodies[method, arm], len(item['terms']), tuple(paid))
            cpu_log[method][arm]['fit32'] = cpu()-start
    check(seal == sha([paid[:16], commits]))
    # Judge-only phase. Neither inputs nor labels appear in the earlier functions.
    goals = words(3385200+g, 256, 12)
    y = np.asarray([plant.answers(system, w) for w in goals])
    grade = {}
    for method in METHODS:
        record = grade[method] = {}
        for arm, item in commits[method].items():
            start = cpu()
            record[arm] = {}
            for cap, head in zip(CAPS, (item['early'], late[method][arm]), strict=True):
                p = api.infer(bodies[method, arm], (np.array(head['w']), head['flip']), goals)
                record[arm][cap] = dict(p=digits(p), hits=int((p == y).sum()),
                                        absolute=int(abs(y-p).sum()))
            cpu_log[method][arm]['judge'] = cpu()-start
        for a, b in [('intact', 'sham'), ('intact', 'restored'), ('deleted', 'none')]:
            check(record[a] == record[b] and late[method][a] == late[method][b])
    return dict(g=g, law=law, paid=paid, prefix=sha(prefix), freeze=seal, commit=commits,
                late=late, goals=sha(goals), y=digits(y), score=grade, cpu=cpu_log)


def compare(cases, left, right):
    def count(row, key):
        return row['score'][key[0]][key[1]][key[2]]['hits']
    d = [count(row, left)-count(row, right) for row in cases]
    return [sum(d), sum(x > 0 for x in d), d.count(0), sum(x < 0 for x in d)]


def report(data):
    rows = data['rows']
    charges = dict(upstream=data['upstream'], recipient_calls=len(rows)*32, masks=len(rows)*128,
                   settings=len(rows)*1536, goal_evaluations=len(rows)*256,
                   comparisons=len(rows)*256*2*len(METHODS)*len(ARMS), cpu=data['cpu'], arms={})
    for arm in ARMS:
        acc = Counter()
        for r in rows:
            for m in METHODS:
                a = r['commit'][m][arm]
                acc.update(dict(candidate_fits=a['trace']['attempts'], heads=2,
                                payload_bytes=len(a['payload'].encode()), graph_bytes=a['size'],
                                nodes=a['nodes'], cells=a['cells'],
                                tied_minima=int(a['trace'].get('ties', 0) > 1)))
                acc.update(r['cpu'][m][arm])
        charges['arms'][arm] = dict(acc)
    summary = {}
    for law in LAWS:
        sub = [v for v in rows if v['law'] == law]
        entry = summary[law] = {}
        for method in METHODS:
            decisions = [v['commit'][method] for v in sub]
            donors = Counter(OP.get(z['intact']['payload'].encode(), 'empty') for z in decisions)
            same = {a: sum(z[a]['payload'] == z['intact']['payload'] for z in decisions)
                    for a in ('misleading', 'irrelevant')}
            same['gaussian'] = sum(v['commit']['gaussian']['intact']['payload'] ==
                                   v['commit'][method]['intact']['payload'] for v in sub)
            body = entry[method] = dict(donors=donors, same_payload=same)
            for cap in CAPS:
                intake = (method, 'intact', cap)
                delta = {a: compare(sub, intake, (method, a, cap))
                         for a in ('deleted', 'none', 'wrong', 'mixed', 'misleading', 'irrelevant')}
                delta['gaussian'] = compare(sub, intake, ('gaussian', 'intact', cap))
                harm = {a: compare(sub, (method, 'none', cap), (method, a, cap))
                        for a in ('misleading', 'irrelevant')}
                values = {a: [sum(v['score'][method][a][cap][k] for v in sub)
                              for k in ('hits', 'absolute')] for a in ARMS}
                body[cap] = dict(values=values, intact_minus=delta, none_minus=harm)
    return dict(plan=PLAN, archive=sha(data), charges=charges, results=summary)


def run(read):
    start = cpu()
    donors, upstream = sources(read)
    elapsed = cpu()-start
    rows = [trial(g, law, donors[str(g)]) for g in range(16) for law in LAWS]
    return dict(plan=PLAN, donors=donors, upstream=upstream, rows=rows,
                cpu=dict(source_checks=elapsed, trials=cpu()-start-elapsed))


def read_source(directory=None):
    if directory is None:
        from aggregate.archive import read
        return read().__getitem__
    return lambda key: json.loads((directory/key).read_bytes())


def packed(data):
    return base64.encodebytes(lzma.compress(canonical(data), preset=5))


def unpack(path):
    return json.loads(lzma.decompress(base64.decodebytes(path.read_bytes())))


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('output', type=Path, help='empty destination for archive and summary')
    p.add_argument('--cache', type=Path, help='use local source records instead of published archive')
    args = p.parse_args()
    check(digest(Path(__file__).with_suffix('.md').read_bytes()) == PLAN)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    check(not any((out/x).exists() for x in ('portable.xz.b64', 'portable.json')))
    data = run(read_source(args.cache))
    (out/'portable.xz.b64').write_bytes(packed(data))
    (out/'portable.json').write_text(json.dumps(report(data), indent=2, sort_keys=True)+'\n')
    print(sha(data))
