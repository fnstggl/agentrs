"""Independent backlog service reconstruction from the published buyer and model records."""
from collections import Counter, defaultdict
from pathlib import Path
from fractions import Fraction
import argparse
import math
import numpy as np

from backlog.review import read_math as m, read_orders as orders, read_mixture as mix
from backlog.review import read_practice as rp
from joints.review.integer_read import Interpreter

check = m.check
METHODS = ('live', 'cache', 'scratch', 'integral', 'paired', 'increment')
EARLY = ('initial', 'n100', 'n1000')
N = (1, 4, 8, 16, 24, 32)
MODES = {'all': N, 'final': (32,)}
D = 6144
BRIEF = ('spec', 'nodes', 'cells', 'raw', 'charge', 'bytes', 'sha')


def snapshots(root, lib, cache):
    # Full training replay if no local optimizer checkpoints were supplied.
    if cache is None:
        return mix.training(root, lib)[0]
    seals = rp.archive(root/'reweight.json.gz')
    out = {}
    for h in range(8):
        init = mix.state(h)
        check(m.sig(init.tobytes()) == seals[h][0]['old'], 'initial state')
        out[h, 0] = init[:, 0]
        for b in [1, 10, 100]:
            record = seals[h][b-1]
            raw = (cache/str(h)/f'{b-1}.state').read_bytes()
            check(m.sig(raw) == record['new'], 'optimizer state')
            s = np.frombuffer(raw, dtype='<f8').reshape(4, 3, 46, 48)
            for j, name in enumerate(mix.MODES):
                check(m.sig(s[j, 0].tobytes()) == record['updates'][name]['seal'], 'prior')
            out[h, b] = s[:, 0]
    return out


def rankers(lib, weights, h, x, y):
    # Same evidence family as the mixture reader. All offers are built from the prefix.
    assert x.shape == y.shape and x.ndim == 2 and x.shape[1] == 12
    rows, loads, e, _ = (arr[0] for arr in mix.estimate(lib, 3, [x], [y]))
    ctrl, base, _ = rp.control(x, y)
    bypass = base > max(rows[:, 14])
    result = {}
    for method in ('live', 'integral', 'paired') + (EARLY if len(x) == 1 else ()):
        i, _, seal = mix.rank(rows, e, method, weights, h, len(x))
        spec = ([ctrl, [], [], []] if bypass else
                [-1, loads[i].tolist(), [rp.ARCS[3][i].tolist(), [1,2,3]], [2,1,1]])
        result[method] = spec
        if method == 'live':
            check(seal == m.sig(weights[h, 100][0].tobytes()), 'applied prior')
    result['cache'] = result['scratch'] = result['live']
    return result


def design(x, y, undo):
    out = np.zeros((12*len(x), 13), np.int64)
    for j, (word, ans) in enumerate(zip(x, y, strict=True)):
        stack = []
        for t, (token, reply) in enumerate(zip(word, ans, strict=True)):
            key, bit = divmod(int(token), 2)
            sign = 2*bit-1
            for index, (v, previous) in enumerate(reversed(stack)):
                if v:
                    out[12*j+t, v-1] += previous*sign*(2 if index == 0 else 1)
            if reply == 1:
                stack = stack[-2:] + [(key, sign)]
            elif undo and stack:
                stack.pop()
    return out


def exact_round(matrix, rhs):
    a = [[Fraction(int(v)) for v in row] for row in np.column_stack((matrix, rhs))]
    for k in range(len(a)):
        pivot = a[k][k]
        a[k] = [v / pivot for v in a[k]]
        for j, row in enumerate(a):
            if j != k and row[k]:
                a[j] = [v - row[k]*t for v, t in zip(row, a[k])]
    return np.array([min(2, max(-2, round(row[-1]))) for row in a])


def incremental(x, y, stats):
    # Rebuild in one pass from raw orders at each call. No saved accumulator used.
    designs = np.array([design(x, y, mode) for mode in (False, True)])
    gram = designs.transpose(0, 2, 1) @ designs
    rhs = designs.transpose(0, 2, 1) @ y.ravel()
    r = (x%2*2-1)*y
    cs = np.array([r[x//2 == j].sum() for j in range(14)], dtype=np.int64)
    body = b''.join(v.astype('<i8').tobytes() for v in (gram, rhs, cs)) + bytes([len(x)])
    dot = np.abs([int(cs.sum())] + [int(cs.sum()-2*t) for t in cs[1:]])
    key = int(np.argmax(dot))
    least = 25*x.size - 100*int(dot[key])
    best = [key, [], [], []]
    for j, writes in enumerate((m.HOLD, m.UNDO)):
        a = gram[j] + np.diag([25]+[40]*12)
        b = 10*rhs[j]
        # Check LS discretization from symbolic integer statistics.
        g = np.linalg.solve(a, b.astype(float))
        rounded = np.clip(np.rint(g), -2, 2).astype(int)
        if np.min(abs(abs(g)%1.-.5)) < 1e-9:
            stats['increment_near_halves'] += 1
            stats['increment_half_changes'] += int(not np.array_equal(exact_round(a, b), rounded))
        z = designs[j] @ rounded
        cost = int(np.dot(z,z) - 20*abs(np.dot(z, y.ravel())))
        if cost < least:
            best, least = [-1, [0]+rounded.tolist(), writes, m.READ], cost
    return best, body


def execute(raw, x, y):
    vm = Interpreter(raw)
    slots = list(vm.initial)
    out = []
    for token, answer in zip(x.T, y.T, strict=True):
        slots, level = vm.step(token, slots)
        out.append(level)
        slots, _ = vm.step(np.where(answer > 0, 29, 28), slots)
    return np.array(out, dtype=np.int16).T


def decode(t, spec, program, goal, seen, stats):
    m.valid(spec)
    expected = rp.program(spec)
    check(all(program[k] == v for k, v in expected.items()), 'spec and program bytes')
    key = expected['sha']
    if key not in seen:
        x, y, z = goal
        tx, ty = np.asarray(t['x']), np.asarray(t['y'])
        # A reply-flipped clone for every possible first intervention position.
        alt = y[:24].copy()
        alt[np.triu_indices(24)] *= -1
        xx = np.concatenate((np.tile(tx, (1,2)), x, x[:24]))
        yy = np.concatenate((np.tile(ty, (1,2)), y, alt))
        v = execute(expected['raw'], xx, yy)
        check(np.array_equal(v, m.trajectory(spec, xx, yy)), 'D01 replay')
        check(np.array_equal(np.tril(v[-24:]), np.tril(v[32:56])), 'future observation')
        check(np.max(abs(v)) <= 8, 'queue range')
        seen[key] = v[:32, :12], v[32:288]
        stats.update(distinct_programs=1, d01_tokens=2*v.size, clones=24)
    return seen[key]


def outcome(f, h, z, ok):
    p = f*h
    err = np.abs(p-z)
    ae = int(err.sum())
    return dict(ae=ae, hits=int((err==0).sum()), error=m.sig(err.astype('u1').tobytes()),
                prediction=m.sig(p.astype('i1').tobytes()), ok=ok,
                q=1-ae/(16*D) if ok else 0.)


def check_step(trial, n, entry, spec, memory, kept, bill, trajectory, stats):
    v, f = trajectory
    x, y = trial['x'][:n], trial['y'][:n]
    px = m.pack([x, y])
    pos, neg = m.products(v[:n], np.array(y))
    h = 1 if pos >= neg else -1
    base = rp.program(spec)
    base.update(head=h, prefix=m.sig(px), transcript=len(px), memory=memory, retained=kept)
    size = len(m.pack(base))
    stats['ties'] += int(pos == neg)
    bill.append(entry['cost'])
    combined = m.total(*bill)
    ok = trial['ok'] and m.eligible(combined)
    base.update(serialized=size, cost=entry['cost'], cumulative=combined, ok=ok)
    check(m.pack(entry) == m.pack(base), 'prefix, memory, sign, price or eligibility')
    stats.update(calls=1, misses=int(not ok), requested_instructions=entry['charge'],
                 head_ticks=12*n, serialized=size, prefix_bytes=len(px))
    return h, ok


def verify(t, ref, service, record, lib, priors, stats, buyer, totals, paired):
    g, kind = t['g'], t['k']
    h = g - m.START
    goal = m.goals(g, kind)
    for r in [service, ref, record]:
        check((r['g'],r['k'],r['sha']) == (g,kind,t['sha']), 'source')
    check(service['buyer'] == t['cost'], 'buyer price')
    check(set(service['work'])==set(record['work'])==set(MODES), 'service arms')
    check(set(service['early'])==set(EARLY) and set(record['first'])==set((*EARLY,'live')), 'practice')
    rotation = h % len(METHODS)
    check(service['rotation']==list(METHODS[rotation:]+METHODS[:rotation]), 'order')
    seen, graded, choices, memories = {}, set(), {}, {}
    x = np.asarray(t['x'])
    y = np.asarray(t['y'])
    for n in N:
        a, b = x[:n], y[:n]
        choices[n] = rankers(lib, priors, h, a, b)
        choices[n]['increment'], memories[n] = incremental(a, b, stats)
        stats.update(prefix_rebuilds=1, ranker_offers=18)
    blank = [0,[],[],[]]
    start = dict(rp.program(blank), head=1, ok=True)
    check(start == service['start'], 'starting control')
    _, f = decode(t, blank, start, goal, seen, stats)
    check(record['start'] == outcome(f, 1, goal[-1], True), 'initial grade')
    graded.add((start['sha'],1))
    totals.add(buyer,kind,'start','control',0,start,record['start'])
    body = priors[h,100][0].tobytes()
    for mode, times in {**MODES, 'early': (1,)}.items():
        calls = service['early'] if mode=='early' else service['work'][mode]
        grades = record['first'] if mode=='early' else record['work'][mode]
        check(set(calls) == set(EARLY if mode=='early' else METHODS), 'caller list')
        if mode != 'early':
            check(set(grades)==set(calls), 'grade list')
        for method, steps in calls.items():
            charges = []
            check(set(steps) == set(map(str,times)), 'deadlines')
            if mode != 'early':
                check(set(steps)==set(grades[method]), 'graded deadlines')
            for n in times:
                item = steps[str(n)]
                actual = grades[method] if mode=='early' else grades[method][str(n)]
                spec = choices[n][method]
                data = memories[n] if method=='increment' else body if method in ('live','cache') else b''
                values = decode(t, spec, item, goal, seen, stats)
                sign, ok = check_step(t, n, item, spec, m.sig(data), len(data), charges, values, stats)
                expected = outcome(values[1], sign, goal[-1], ok)
                check(m.pack(expected)==m.pack(actual), ('grade',method,n))
                totals.add(buyer,kind,mode,method,n,item,actual)
                graded.add((item['sha'], sign))
                if mode != 'early' and method in ('live','paired','integral') and n in (16,32):
                    original = ref['arms'][method+('-cold' if n==32 else '')]
                    check(all(item[q]==original[q] for q in (*BRIEF,'prefix')), 'previous release')
                    stats['original_programs'] += 1
                if mode!='early' and method in ('cache','scratch'):
                    one = calls['live'][str(n)]
                    check(all(item[q]==one[q] for q in (*BRIEF,'head','prefix','transcript')), 'retention comparison')
                    check(actual==grades['live'][str(n)], 'retention quality')
                    stats['cache_matches'] += 1
                if mode=='final':
                    full = service['work']['all'][method]['32']
                    check(all(item[q]==full[q] for q in (*BRIEF, 'head','prefix','transcript',
                          'memory','retained','serialized')), 'final parity')
                    check(actual == record['work']['all'][method]['32'], 'final grade parity')
                    stats['final_matches'] += 1
            if mode!='early':
                paired.append((buyer, g, kind, mode, method, charges,
                               [grades[method][str(n)]['q'] for n in times]))
    check(record['first']['live']==record['work']['all']['live']['1'], 'first reuse')
    live = service['work']['all']['live']['1']
    for m0 in EARLY:
        arm = service['early'][m0]['1']
        stats.update(early_bytes_changed=int(live['sha']!=arm['sha']),
                     early_sign_changed=int(live['head']!=arm['head']),
                     early_forecast_changed=int(record['first'][m0]!=record['first']['live']))
    for n in N:
        p = str(n)
        a, b = (service['work']['all'][k][p] for k in ('live','integral'))
        u, v = (record['work']['all'][k][p] for k in ('live','integral'))
        stats['integral_bytes_changed_'+p] += int(a['sha']!=b['sha'])
        stats['integral_forecast_changed_'+p] += int(u['prediction']!=v['prediction'])

    check(record['executions']==len(graded), 'judge cache')
    m.eligible(record['cost'])
    stats.update(installations=1, judge_cpu=record['cost']['cpu'], judge_wall=record['cost']['wall'],
                 judge_executions=len(graded), buyer_cpu=t['cost']['cpu'], buyer_wall=t['cost']['wall'],
                 fees=t['moves'], start=1)
    stats['max_buyer_kib']=max(stats['max_buyer_kib'],t['cost']['kib'])
    stats['max_judge_kib']=max(stats['max_judge_kib'],record['cost']['kib'])


class Totals:
    def __init__(self):
        self.sums = defaultdict(list)
        self.final = defaultdict(list)

    def add(self, buyer, kind, mode, method, n, entry, grade):
        key = f'{mode}/{method}/{n}'
        price = entry.get('cost', dict(cpu=0, wall=0, kib=0))
        cum = entry.get('cumulative', price)
        self.sums[key].append((kind, grade['q'], grade['hits'], grade['ae'], int(grade['ok']),
                              price['cpu'], price['wall'], cum['cpu'], cum['wall'], cum['kib'],
                              entry.get('retained', 0), entry.get('serialized', 0)))
        if n == 32:
            self.final[buyer, mode, method].append((grade['q'],cum['cpu']))

    def summary(self):
        def mean(a):
            return math.fsum(a)/len(a)
        by_stage = {}
        for group, samples in self.sums.items():
            _, q, hits, ae, ok, cpu, wall, ccpu, cwall, kib, stored, size = zip(*samples)
            by_stage[group] = [sum(ok), sum(hits), sum(ae), mean(q), sum(cpu), sum(wall), sum(ccpu),
                               sum(cwall), max(ccpu), max(kib), max(stored), sum(size),
                               *[mean([v[1] for v in samples if v[0]==k]) for k in m.LAWS]]
        final = {f'{b}/{mode}/{key}': [mean(q), sum(costs)]
                 for (b,mode,key),s in self.final.items() for q,costs in [zip(*s)]}
        return dict(fields='eligible hits raw_absolute_error mean_q cpu wall cumulative_cpu cumulative_wall max_cumulative_cpu max_kib max_retained serialized'.split()+list(m.LAWS),
                    releases=by_stage, by_buyer_columns=['mean_q','cumulative_cpu'], by_buyer=final)


def comparison(pairs):
    catalog = {}
    for buyer, group, law, mode, method, costs, q in pairs:
        service = m.total(*costs)
        record = (service['cpu'], math.fsum(q)/len(q), q[-1])
        catalog.setdefault((mode,group,buyer,law),{})[method] = record
    summary = {}
    for mode in MODES:
        table = {k:v for k,v in catalog.items() if k[0]==mode}
        for method in METHODS:
            def aggregate(z):
                a = [u[method] for u in z]
                return [math.fsum(seq)/len(seq) for seq in zip(*a)]
            rows = list(table.values())
            whole = aggregate(rows)
            groups = [aggregate([v for k,v in table.items() if k[1]==h])
                      for h in range(m.START,m.START+8)]
            vs = [u['live'] for u in rows]
            direct = [u[method] for u in rows]
            summary[f'{mode}/{method}'] = dict(
                mean_cpu=whole[0], mean_quality=whole[1], final_quality=whole[2],
                mean_cpu_by_history=[v[0] for v in groups],
                mean_quality_by_history=[v[1] for v in groups],
                matched=sum(abs(a[1]-b[1])<=.005 for a,b in zip(vs,direct)),
                live_20_pct_and_matched=sum(a[0]<=.8*b[0] and abs(a[1]-b[1])<=.005
                                           for a,b in zip(vs,direct)),
                live_cpu_ratio=math.fsum(z[0] for z in vs)/math.fsum(z[0] for z in direct))
    return summary


def run(root, lib, priors, buyers):
    by_name = {}
    totals = Totals()
    paired = []
    for buyer in buyers:
        stats=Counter()
        traces = [m.read(root, f'{prefix}-{buyer}') for prefix in ('buy','check','mix','service','grade-service')]
        for tape, replay, ref, service, grade in zip(*traces, strict=True):
            try:
                orders.order(tape,replay,buyer)
                stats.update(replay_cpu=replay['cost']['cpu'], replay_wall=replay['cost']['wall'])
                verify(tape,ref,service,grade,lib,priors,stats,buyer,totals,paired)
            except Exception as e:
                raise ValueError((buyer,tape['g'],tape['k'])) from e
        by_name[buyer] = stats
    return dict(stats=by_name, decision=totals.summary(), pair=comparison(paired))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library')
    parser.add_argument('--root', type=Path, default=Path('backlog'))
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--buyers', nargs='+', default=m.BUYERS)
    args=parser.parse_args()
    native=mix.library(args.library)
    params=snapshots(args.root,native,args.cache)
    print(m.pack(run(args.root,native,params,args.buyers)).decode())
