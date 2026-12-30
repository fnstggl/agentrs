"""Independent reconstruction of development tapes and grades. See preflight.md."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import sys

import numpy as np

# Shared exact additive DP and canonical compiler, no acquisition, inference or judge imports.
from reconcile.assign import fit
from lab.linkage import compile_match
from lab.graph import Program
from lab.integer_batch import run

N = dict(direct=[4]*4, range=[4, 6, 4, 2], peak=[1, 3, 5, 7])
FIX = ['direct', list(range(9)), []]
LAWS = ['installed', *N]
BUY = ['active', 'blind', 'uniform']
KIND = ['keep', 'invert', *N]
LN = math.log(math.factorial(9))


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def near(x, y, context):
    a, b = np.asarray(x), np.asarray(y)
    require(a.shape == b.shape and np.allclose(a, b, rtol=2e-11, atol=2e-12), context)


def digest(obj):
    if not isinstance(obj, bytes):
        obj = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(obj).hexdigest()


def generate(group):
    """Reconstruct the primitive random draws once per group, before projecting to the five tasks."""
    r = Random(2606140+group)
    p, q = [r.sample(range(9), 9) for _ in range(2)]
    code = r.randrange(2)
    def events(seed, size):
        r = Random(seed+group)
        sample = lambda: [r.randrange(4) for _ in range(27)]
        raw, match = [], []
        for _ in range(size):
            status = r.randrange(2)
            x, y = sample(), sample()
            out = [x]
            for _ in range(9):
                swap = r.randrange(5) >= 3
                repl = sample()
                out.append(repl if swap else (x if status else y))
            match.append(status)
            raw.append(out)
        return np.asarray(raw).reshape(size, 10, 3, 9), np.asarray(match)
    pool, fresh = events(2706140, 46), events(2806140, 512)
    for k in KIND:
        spec = FIX if k in KIND[:2] else [k, p, [] if k == 'direct' else q]
        flip = KIND.index(k) if k in KIND[:2] else code
        def project(draw):
            raw, status = draw
            first = raw[:, 0]
            j = np.arange(1, 10)
            z = raw[:, j, 1, spec[1]]
            if k == 'range':
                z = abs(z-raw[:, j, 2, q])
            elif k == 'peak':
                z = np.maximum(z, raw[:, j, 0, q])
            return np.concatenate((first, z[:, None]), axis=1), status ^ flip
        x, y = project(pool)
        public = np.concatenate((np.broadcast_to(np.arange(2)[:, None, None]*3, (2, 4, 9)), x))
        yield k, spec, public, np.r_[1-flip, flip, y], project(fresh)


def odds(rows, spec):
    """Integer products for the linked and unrelated likelihoods after clearing denominators."""
    law, p, q = spec
    h, x, y, b = np.moveaxis(rows, 1, 0)
    value = x[:, p]
    if q:
        value = abs(value-y[:, q]) if law == 'range' else np.maximum(value, h[:, q])
    n = np.asarray(N[law])[b]
    num = np.prod(2*n+48*(b == value), axis=1, dtype=np.int64)
    den = np.prod(5*n, axis=1, dtype=np.int64)
    require(np.all(num != den), 'exact tie')
    return num, den


@lru_cache(maxsize=256)
def assigned(shape, raw, marginal):
    return fit(np.frombuffer(raw, dtype='d').reshape(shape), marginal)


def solve(weights, phase, counts):
    r = weights.ndim-1
    counts[phase+'-'+str(r)] += 1
    return assigned(weights.shape, weights.tobytes(), phase in ('bid', 'law'))


class Replay:
    def __init__(self, public):
        self.public = public
        h, x, y, b = np.moveaxis(public, 1, 0)
        self.base, self.f, self.gain = {}, {}, {}
        for law in N:
            sig = x
            if law != 'direct':
                sig = (np.maximum(x[:, :, None], h[:, None]) if law == 'peak'
                       else abs(x[:, :, None]-y[:, None]))
            levels = np.asarray(N[law])[b]
            self.base[law] = np.log(levels[2:]/16).sum()
            self.gain[law] = 24/levels
            shape = (48, 9)+(1,)*(sig.ndim-1)
            self.f[law] = ((b.reshape(shape) == sig[:, None]) *
                           np.log1p(self.gain[law]).reshape(shape))
        a, b = odds(public, FIX)
        self.installed = a/b

    def posterior(self, yes, stats, counts, phase):
        evidence = [self.base['direct']+math.log(2)+np.log(self.installed[yes]).sum()]
        modes, post = dict(installed=FIX), {}
        for law in N:
            cost = self.f[law][yes].sum(0)
            p, q, obj, logz, m = solve(cost, phase, counts)
            modes[law] = [law, p, q]
            report = stats[law]
            near([obj, logz], [report['mode'], report['partition']], 'assignment evidence')
            require(report['marginal'] == digest(m.astype('<f8').tobytes()), 'marginal bytes')
            for i in range(m.ndim):
                near(np.moveaxis(m, i, 0).reshape(9, -1).sum(1), np.ones(9), 'marginal sum')
            post[law] = m
            evidence.append(self.base[law]+logz-(cost.ndim-1)*LN+9*len(yes)*math.log(.4))
        w = np.exp(np.asarray(evidence)-max(evidence))
        return w/w.sum(), modes, post

    def binary64(self, yes, t, post):
        # Secondary guard for tiny scores. Match the published order of floating point
        # operations, independently of the Bernoulli formula used in the main audit.
        def flat(u):
            return u.reshape(48, 9, -1).sum(axis=2)
        base = 9*math.log(.4)
        identity = self.f['direct'][:, range(9), range(9)].sum(1)+9*np.log(.4)
        logs = [math.log(2)+self.base['direct']+identity[yes].sum()]
        for law in N:
            z = t['post'][law]['partition']
            logs.append(self.base[law]+len(yes)*base+z-math.lgamma(10)*(post[law].ndim-1))
        mass = np.exp(np.asarray(logs)-max(logs))
        mass /= mass.sum()
        value = np.zeros(48)
        linked = mass[0]*np.exp(identity)
        for law, w in zip(N, mass[1:]):
            fac = .4*np.exp(self.f[law])
            tilt = fac*post[law]
            z = flat(tilt)
            term = w*np.prod(z, axis=1)
            linked += term
            kl = (flat(tilt*np.log(fac))/z-np.log(z)).sum(1)
            value += term*np.maximum(kl, 0.)
        require(np.array_equal(mass, t['model']) and np.array_equal(value/(1+linked), t['value'])
                and np.array_equal(linked/(1+linked), t['forecast']), 'binary64 acquisition')


    def ask(self, paid, buyer, events, counts):
        require(len(events) == len(paid) == 32 and len(dict(paid)) == 32, 'duplicate index')
        queue, yes = [], []
        for j, ((i, bit), ev) in enumerate(zip(paid, events)):
            t = ev['details']
            require(ev['choice'] == i and ev['before'] == digest([paid[:j], i, t]), 'precommit')
            if (buyer == 'active' and j in (2, 6, 10, 14, 16, 20, 24, 28)) or (buyer == 'blind' and j == 2):
                w, _, post = self.posterior(yes, t['post'], counts, 'bid')
                self.binary64(yes, t, post)
                near(w, t['model'], 'inquiry class weights')
                total, value = 1+w[0]*self.installed, np.zeros(48)
                for weight, law in zip(w[1:], N):
                    # KL of Bernoulli tilting on "this binding gives the reported level".
                    hit = (self.f[law] > 0).reshape(48, 9, -1)
                    prob = np.einsum('tji,ji->tj', hit, post[law].reshape(9, -1))
                    c = self.gain[law]
                    norm = 1+c*prob
                    mass = weight * (.4*norm).prod(1)
                    kl = (prob*(1+c)/norm*np.log1p(c)-np.log(norm)).sum(1)
                    total += mass
                    value += mass*np.maximum(0, kl)
                near(1-1/total, t['forecast'], 'positive forecast')
                near(value/total, t['value'], 'information objective')
                left = sorted(set(range(48))-dict(paid[:j]).keys())
                queue = sorted(left, key=lambda m: -t['value'][m])
                require(queue == t['order'], 'stable order')
                counts['blocks'] += 1
                check_order = sorted(left, key=lambda m: -value[m]/total[m])
                if queue != check_order:
                    counts['rank_rounding'] += 1
                size = 30 if buyer == 'blind' else min(4, 16-j if j < 16 else 32-j)
                if queue[:size] != check_order[:size]:
                    counts['chosen_rounding'] += 1
                if buyer == 'blind' and set(queue[:14]) != set(check_order[:14]):
                    counts['blind16_rounding'] += 1
                if set(queue[:size]) != set(check_order[:size]):
                    counts['subset_rounding'] += 1
            else:
                require(t == {}, 'unannounced refresh')
            require(i == (queue.pop(0) if queue else j), 'purchase')
            if j >= 2 and bit != paid[1][1]:
                yes.append(i)
                counts['positive16' if j < 16 else 'laterPositive'] += 1

    def infer(self, prefix, lock, counts):
        require(digest(prefix) == lock['prefix'], 'prefix')
        y = prefix[1][1]
        pos = [i for i, a in prefix[2:] if a != y]
        neg = [i for i, a in prefix[2:] if a == y]
        unknown = sorted(set(range(48))-dict(prefix).keys())
        detail = lock['inference']
        w, modes, post = self.posterior(pos, detail['stats'], counts, 'law')
        near(w, detail['law'], 'class probabilities')
        best = LAWS[np.argmax(w)]
        require(modes == detail['mode'] and best == detail['best'], 'selected class')
        def observed(spec):
            a, b = odds(self.public, spec)
            ll = np.log(a[pos]/b[pos]).sum()+np.log((a[unknown]+b[unknown])/(2*b[unknown])).sum()
            return ll+self.base[spec[0]]
        scores = dict(installed=observed(FIX)+math.log(2))
        em, margin = dict(installed=FIX), dict(installed=FIX)
        for law in N:
            p, q, *_ = solve(post[law], 'margin', counts)
            margin[law] = [law, p, q]
            f = self.f[law]
            rng = Random(2906140)
            starts = [np.zeros(48), np.full(48, .5)]+[
                np.array([float(rng.randrange(2)) for _ in range(48)]) for _ in range(2)]
            trials = detail['stats'][law]['trials']
            winner = -math.inf
            for r, steps in zip(starts, trials, strict=True):
                seen = []
                require(1 <= len(steps) <= 6, 'iteration count')
                for k, (p, q, obj, repeat) in enumerate(steps):
                    r[[0, 1]+neg], r[pos] = 0, 1
                    weights = (r @ f.reshape(48, -1)).reshape(f.shape[1:])
                    a, b, *_ = solve(weights, 'em', counts)
                    require((a, b) == (p, q), 'EM traceback')
                    model = [law, p, q]
                    near(observed(model), obj, 'observed mixture log likelihood')
                    if obj > winner:
                        em[law], winner = model, obj
                    require(repeat == (model in seen) and (repeat or k == 5) == (k == len(steps)-1),
                            'stopping rule')
                    seen.append(model)
                    # Preserve binary64 update order for tied assignment objectives.
                    ll = 9*np.log(.4)+f[(slice(None), range(9), p)+((q,) if q else ())].sum(1)
                    r = 1/(1+np.exp(-ll))
                    num, den = odds(self.public, model)
                    near(num/(num+den), r, 'responsibilities')
                counts['repeated' if repeat else 'hit_cap'] += 1
            scores[law] = observed(em[law])-(f.ndim-2)*LN
        require(margin == detail['margin'] and em == detail['em'], 'best visited')
        for law in LAWS:
            near(scores[law], detail['score'][law], 'penalized score')
        joint = max(scores, key=scores.get)
        require(max(detail['score'], key=detail['score'].get) == joint, 'joint choice')
        proposals = dict(installed=FIX, direct=modes['direct'], mode=modes[best],
                         marginal=margin[best], em=em[best], joint=em[joint])
        require(proposals == {k: a['spec'] for k, a in lock['graphs'].items()}, 'proposal lock')


def grade(goals, truth, tape, judged, stats, totals):
    rows, y = goals
    h, x, z, b = np.moveaxis(rows, 1, 0)
    tokens = np.column_stack((h, x+4*z+16*b))
    num, den = odds(rows, truth)
    privileged = (num > den).astype(int)
    require(judged['truth'] == digest(y.tolist()), 'test labels')
    cache = {}
    def decision(spec):
        key = digest(spec)
        if key not in cache:
            raw = compile_match(spec).dump()
            vm = Program.load(raw)
            require(vm.dump() == raw, 'program serialization')
            pred = run(vm, tokens)[:, -1]
            a, b = odds(rows, spec)
            require(np.array_equal(pred, a > b), 'D01 vs exact odds')
            require(vm.run(tokens[0].tolist())[-1] == pred[0], 'scalar step')
            cache[key] = pred, digest(raw.encode()), len(raw.encode())
        return cache[key]
    code = tape['paid'][1][1]
    require(np.array_equal(privileged, decision(truth)[0]), 'reference')
    def check(name, pred, report):
        coded = pred ^ code
        hits = int(np.count_nonzero(coded == y))
        loss = (pred != privileged)*(abs(num-den)/(num+den))
        acc = np.where(pred, num, den)/(num+den)
        near([acc.sum(), loss.sum()], [report['expected'], report['regret']], 'regret')
        require(report['hits'] == hits and report['decisions'] == ''.join(map(str, coded.tolist())),
                'fresh forecasts')
        totals[name] += np.asarray([hits, acc.sum(), loss.sum(), np.count_nonzero(loss)])
    check('oracle', privileged, judged['oracle'])
    checked = set()
    require(set(tape['locks']) == {'16', '32'}, 'lock set')
    for n, lock in tape['locks'].items():
        for arm, saved in lock['graphs'].items():
            spec = saved['spec']
            pred, key, size = decision(spec)
            require((key, size) == (saved['key'], saved['bytes']), 'program commitment')
            law, p, q = spec
            right = int(law == truth[0])
            first = sum(i == j for i, j in zip(p, truth[1]))
            second = right*sum(i == j for i, j in zip(q, truth[2]))
            binding = 0 if not right else sum(p[j] == truth[1][j] and (not q or q[j] == truth[2][j])
                                for j in range(9))
            for cap in (16, 32):
                if cap < int(n):
                    continue
                label = f'{arm}-{n}-{cap}'
                report = judged['scores'][label]
                fields = dict(law=right, first=first, second=second, binding=binding,
                              natural=int(pred.sum()), flip=code, lock=key)
                require(fields.items() <= report.items(), 'grade metadata')
                check(label, pred, report)
                checked.add(label)
    require(checked == judged['scores'].keys(), 'grade set')
    stats['programs_after_within_case_reuse'] += len(cache)
    stats['grades'] += len(checked)


def totals_dict():
    return defaultdict(lambda: np.zeros(4))


def run_all(folder):
    keys = {(folder/'base'/f'{b}.key').read_bytes() for b in BUY}
    require(len(keys) == 1, 'source manifest mismatch')
    manifest = keys.pop()
    files = json.loads(manifest)
    expected = {f'reconcile/{n}' for n in ('source.py', 'trial.py', 'baselines.py', 'assign.py',
                                            'assign.cpp', 'plan.md', 'screen.md')}
    expected |= {'lab/graph.py', 'lab/linkage.py', 'lab/integer_batch.py', 'bookflow/compile.py'}
    require(set(files) == expected, 'source list')
    require(all(digest(Path(name).read_bytes()) == lock for name, lock in files.items()), 'source drift')
    names = {f'{g}-{k}-{buyer}.json' for g in range(16) for k in KIND for buyer in BUY}
    for part in ('scores', 'base'):
        require({p.name for p in (folder/part).glob('*.json')} == names, 'coverage')
    counts, gauges, stats = defaultdict(Counter), defaultdict(totals_dict), Counter()
    by_class = defaultdict(Counter)
    records = {}
    for g in range(16):
        for kind, truth, x, y, goals in generate(g):
            model = Replay(x)
            for buyer in BUY:
                name = f'{g}-{kind}-{buyer}.json'
                tape, bill = json.loads((folder/'base'/name).read_bytes())
                judge, elapsed = json.loads((folder/'scores'/name).read_bytes())
                records[name] = [digest(tape), digest(judge)]
                require(bill['peak_kib'] > 0 and set(bill) == {
                    'peak_kib', 'setup', 'buy16', 'fit16', 'buy32', 'fit32', 'end'}, 'meter')
                for cost in [elapsed]+[v for k, v in bill.items() if k != 'peak_kib']:
                    require(len(cost) == 2 and all(math.isfinite(c) and c >= 0 for c in cost), 'time')
                require(digest(x.tolist()) == digest(tape['pool']), 'simulation')
                paid = tape['paid']
                require(all(type(i) is type(a) is int and i in range(48) and y[i] == a
                            for i, a in paid), 'paid label')
                require(paid[:2] == [[0, int(y[0])], [1, int(y[1])]], 'fixtures')
                count = Counter()
                model.ask(paid, buyer, tape['events'], count)
                for cap, lock in tape['locks'].items():
                    model.infer(paid[:int(cap)], lock, count)
                counts[buyer].update(count)
                pair = buyer+'-'+kind
                by_class[pair].update({k: count[k] for k in ('positive16', 'laterPositive',
                                      'rank_rounding', 'chosen_rounding', 'subset_rounding')})
                grade(goals, truth, tape, judge, stats, gauges[pair])
                if kind == 'keep':
                    records[name].append(digest([[i for i, a in paid], tape['locks']['16']['graphs'],
                                                 tape['locks']['32']['graphs']]))
                elif kind == 'invert':
                    require(records[f'{g}-keep-{buyer}.json'][2] ==
                            digest([[i for i, a in paid], tape['locks']['16']['graphs'],
                                    tape['locks']['32']['graphs']]), 'orientation invariance')
        print('group', g, file=sys.stderr, flush=True)
    for buyer, count in counts.items():
        for r in [1, 2]:
            width = sum((math.comb(9, j)*(9-j))**r for j in range(9))
            calls = sum(count[f'{phase}-{r}']*(3 if phase in ('bid', 'law') else 1)
                        for phase in ('bid', 'law', 'margin', 'em'))
            count['edge_visits_bound'] += calls*width
    compact = {}
    for key, grades in gauges.items():
        compact[key] = {arm: [int(hit), round(exp, 8), round(loss, 8), int(diff)]
                        for arm, (hit, exp, loss, diff) in grades.items() if not arm.endswith('-16-32')}
    return dict(manifest=digest(manifest), replay=digest(records), cases=len(names), work=counts,
                fields=['hits', 'expected', 'regret', 'different_from_reference'],
                totals_per_8192=compact, acquisition=by_class, stats=stats)


if __name__ == '__main__':
    print(json.dumps(run_all(Path(sys.argv[1])), sort_keys=True, separators=(',', ':')))
