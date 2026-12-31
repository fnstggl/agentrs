"""Independent nomination reconstruction for the infix screen, including both banks."""
from collections import Counter
from functools import lru_cache
from itertools import permutations
from math import factorial, prod, fsum
from pathlib import Path
from random import Random
import ctypes as ct
import hashlib
import json
import os
import sys

import numpy as np


LAWS = ('immediate', 'priority', 'pending')
BASIC = [LAWS[0], list(range(21))]
ATOM = 2 * factorial(21)
N = 6**7
PERMS = tuple(permutations(range(3)))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    if type(data) is not bytes:
        data = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


@lru_cache(1)
def lib():
    h = ct.CDLL(os.environ['INFIX_REVIEW_LIB'])
    I, P = ct.c_int, ct.c_void_p
    for f, size, result in [(h.profiles, 3, None), (h.survivors, 5, I), (h.stream, 1, None)]:
        f.argtypes = [I, I] + [P]*size
        f.restype = result
    return h


def expressions(words, max_len=13):
    data = np.zeros((len(words), 14), dtype='u1')
    for i, w in enumerate(words):
        check(1 <= len(w) <= max_len and all(type(t) is int for t in w)
              and 0 <= w[0] <= 6 and all(7 <= t <= 153 for t in w[1:]), 'word')
        data[i, 0] = len(w)
        data[i, 1:1+len(w)] = w
    return data


def score(pool, words):
    check(pool and all(sorted(row) == BASIC[1] for law, row in pool), 'dictionary')
    models = np.array([[LAWS.index(law), *row] for law, row in pool], dtype='u1')
    data = expressions(words)
    out = np.empty((len(pool), len(words)), dtype='u1')
    lib().profiles(*out.shape, models.ctypes.data, data.ctypes.data, out.ctypes.data)
    return out.astype('i2')


@lru_cache(2)
def queries(native):
    if native:
        r = np.random.default_rng(12351041)
        w = r.integers(7, 154, (1024, 13), dtype='i4')
        w[:, 0] = r.integers(0, 7, 1024)
        return [row[:(7,8,10,13)[i//256]].tolist() for i, row in enumerate(w)]
    r = Random(16096350)
    return [[r.randrange(7)] + [7*(r.randrange(21)+1)+r.randrange(7) for _ in range(k)]
            for k in (6, 7, 9, 12) for _ in range(256)]


def decode(x, y):
    check(len(x) == len(y) and len(x) in (16, 23, 29, 32) and x[0] == [1]
          and all(type(t) is int and 0 <= t <= 6 for t in y) and y[0] in (1, 5), 'prefix')
    expressions(x, 6)
    flip = y[0] == 5
    z = [6-t if flip else t for t in y]
    n = {16:15, 23:20, 29:20, 32:21}[len(x)]
    check(x[1:n+1] == [[1, 7*i+5] for i in range(1, n+1)] and
          all(len(w) >= 3 for w in x[n+1:]), 'calibration layout')
    # Invert the seven answers between ratings one and five.
    seen = [(1, 5, 6, 0, 4, 3, 2).index(t) for t in z[1:n+1]]
    rest = sorted((Counter({i:3 for i in range(7)}) - Counter(seen)).elements())
    check(len(seen)+len(rest) == 21, 'multiplicity')
    return flip, seen, rest, z


def slots(functions):
    return [3*f+functions[:j].count(f) for j, f in enumerate(functions)]


def canonical(functions):
    return [f+7*(p%3) for p, f in zip(slots(functions), functions)]


@lru_cache(1)
def tiers():
    a = np.empty((N, 21), dtype='u1')
    for f in range(7):
        a[:, 3*f:3*f+3] = np.array(PERMS)[np.arange(N)//6**f % 6]
    return a


def exact(functions, tail, answers):
    # Evaluate each entire labeling independently with first-contradiction stopping.
    tokens = expressions(tail, 6)
    labels = np.asarray(answers, dtype='u1')
    models = np.empty((N, 22), dtype='u1')
    models[:, 1:] = 7*tiers()[:, slots(functions)] + np.array(functions, dtype='u1')
    info, bank = {}, {}
    for k, law in enumerate(LAWS):
        n = N if k else 1
        models[:n, 0] = k
        ids, attempts = np.empty(n, dtype='i4'), np.zeros(len(tail), dtype='i4')
        left = lib().survivors(n, len(tail), models.ctypes.data, tokens.ctypes.data,
                               labels.ctypes.data, attempts.ctypes.data, ids.ctypes.data)
        ids = ids[:left]
        check(left <= 512, 'late subset replay unsupported')
        bank[law] = models[ids, 1:].tolist()
        info[law] = dict(count=left*(1 if k else N), represented=left,
                         checks=int(attempts.sum()), hash=digest(ids.astype('<i4').tobytes()),
                         patterns=sum(3**(len(w)-1) if k else 1
                                      for w, a in zip(tail, attempts) if a))
    return info, bank


def sampled(seen, rest, ways):
    rng = np.random.default_rng(16196350)
    info, bank = {}, {}
    for k, law in enumerate(LAWS):
        info[law] = dict(count=ways*N, represented=512, checks=0, patterns=0, hash=None)
        bank[law] = []
        for _ in range(512):
            functions = seen+rng.permutation(rest).tolist()
            if not k:
                row = canonical(functions)
            else:
                a = int(rng.integers(N))
                row = [f+7*PERMS[(a//6**f)%6][p%3] for f,p in zip(functions, slots(functions))]
            bank[law].append(row)
    return info, bank


def draw_bank(k, seen, rest, ways):
    # Native traversal at the early cap starts at the empty dictionary.
    # The remaining semantic combinations have a closed multinomial count.
    if k == 0 and ways <= 512:
        return [canonical(seen+list(tail)) for tail in sorted(set(permutations(rest)))]
    stream = np.empty(50000, dtype='u8')
    lib().stream(2901293+k, len(stream), stream.ctypes.data)
    words = iter(stream.tolist())

    def take(n, wide=False):
        while True:
            t = next(words)
            if wide:
                t = (t << 64) + next(words)
            if t >= (1 << (128 if wide else 64)) % n:
                return t % n

    result = []
    for _ in range(512):
        take(ways*N, True)
        levels = [list(range(3)) for _ in range(7)]
        remaining = Counter(rest)
        row, count = [], ways
        for j in range(21):
            pos = take(count)
            if j < len(seen):
                f = seen[j]
            else:
                for f in range(7):
                    size = count*remaining[f]//(21-j)
                    if pos < size:
                        count = size
                        remaining[f] -= 1
                        break
                    pos -= size
                else:
                    raise ValueError('unrank failed')
            rank = levels[f].pop(take(len(levels[f])) if k else 0)
            row.append(f+7*rank)
        result.append(row)
    return result


def placement(n, tail, structural):
    # A native completion is sorted by the sequence of assigned codes
    # in its greedy variable order. Conditioning erases no order inversions.
    free = set(range(21))
    queue = [{t//7-1 for t in w[1:]} for w in tail]
    def size(j):
        return (1 if j<n else 7)*(3 if structural else 1)
    def cost(keys):
        return prod(size(j) for j in keys & free) if keys & free else 0
    sequence = []
    while queue:
        picked = min(queue, key=cost)
        queue.remove(picked)
        sequence.extend(sorted(picked & free, key=lambda j: (size(j),j)))
        free -= picked
    return sequence+sorted(free, key=lambda j: (size(j),j))


def vote(z, masses, integer):
    m = z.shape[1]
    if integer:
        check(sum(masses)*m < 2**63, 'vote range')
        # Sum over alternatives by response rather than scatter by bank row.
        tally = np.array([np.asarray(masses, dtype='i8') @ (z==j) for j in range(7)])
        return tally[z, np.arange(m)].sum(axis=1)
    tally = np.array([np.bincount(vec, weights=masses, minlength=7) for vec in z.T])
    return tally[np.arange(m), z].mean(axis=1)


def primary(x, target, flip, atom, info, bank):
    pool, weights = [], []
    for law in LAWS:
        for row in bank[law]:
            pool.append([law, row])
            weights.append(512*info[law]['count']//len(bank[law]))
    if atom:
        check(sum(weights) < 512*ATOM, 'atom not dominant')
        pool.insert(0, BASIC)
        weights.insert(0, 512*ATOM)
    check(np.all(score(pool, x)==target), 'conditional inconsistency')
    receipt = dict(strata=info, flag=flip, installed=atom,
                   bank=digest([pool, weights]), size=len(pool))
    if atom:
        receipt.update(top=0, profiles=0, decision='dominant atom')
        return BASIC, receipt, None
    z = score(pool, queries(False))
    u = vote(6-z if flip else z, weights, True)
    winner = max(range(len(u)), key=u.__getitem__)
    receipt.update(top=winner, profiles=z.size, decision='agreement', best=int(u[winner]),
                   scale=sum(weights)*z.shape[1], utilities=digest(u.astype('<i8').tobytes()))
    best = np.flatnonzero(u==u[winner])
    keys = {(pool[i][0], tuple(pool[i][1])) for i in best}
    return pool[winner], receipt, (len(best),len(keys))


def rival(x, y, flip, atom, seen, rest, ways, info, bank):
    def key(k, row):
        return (k, tuple(row))

    pool = {key(0, BASIC[1]):ATOM} if atom else {}
    strata = []
    tail = x[1+len(seen):]
    total, states, full = ATOM if atom else 0, 0, True
    for reverse in (False, True):
        for k, law in enumerate(LAWS):
            ok = flip == reverse
            mass = info[law]['count'] if ok else 0
            unique = mass if k else mass//N
            sampled = unique > 512
            full &= not sampled
            total += mass
            states += unique
            active = len({t//7 for w in tail for t in w[1:]}) if ok else 0
            strata.append(dict(style=law, reverse=reverse, base=mass, count=mass, estimated=mass,
                               complete=True, sampled=int(sampled), retained=min(512, unique),
                               unary=N*ways if ok else 0, active=active, rejected=0,
                               accepted=512*sampled, drawn=512*sampled, state_cap=0, edge_cap=0))
            if not mass:
                continue
            if tail:
                index = placement(len(seen), tail, k!=0)
                rows = sorted(bank[law], key=lambda r: tuple(r[j] for j in index))
            else:
                rows = draw_bank(k, seen, rest, ways)
            check(len(rows)==min(unique,512), 'native retained count')
            for r in rows:
                p = key(k, r)
                pool[p] = pool.get(p, 0) + mass/len(rows)
    models = [[LAWS[k], list(r)] for k,r in pool]
    a = score(models, x)
    err = np.stack([np.abs(a-y).sum(1), np.abs(6-a-y).sum(1)], axis=1)
    check(np.all(err[:,int(flip)]==0) and np.all(err[:,int(not flip)]>0), 'rival inconsistency')
    denominator = fsum(pool.values())
    weights = [w/denominator for w in pool.values()]
    masses = [1 if k else N+ATOM*(list(row)==BASIC[1]) for k,row in pool]
    if full:
        check(sum(masses)==total and states==len(pool), 'full support')
    if len(models)==1:
        utilities, calls = [1.], 0
    else:
        pred = score(models, queries(True))
        utilities = vote(6-pred if flip else pred, weights, False).tolist()
        calls = pred.size
    order = sorted(range(len(models)), key=lambda i:(-utilities[i], -weights[i], i))
    ranked = [models[j] for j in order]
    columns = dict(agreement=utilities, flags=[flip]*len(models), errors=err.tolist(),
                   masses=masses, weights=weights)
    decisions = {name:digest([values[j] for j in order]) for name,values in columns.items()}
    summary = dict(proposals=digest(ranked), count=len(models), complete=True, canonical=states,
                   full_support=full, total_mass=total, strata=strata, decisions=decisions,
                   chosen=[utilities[order[0]],weights[order[0]]], mock_rollouts=calls,
                   paid_checks=len(x)*(1+len(models)))
    return ranked[0], summary


def reconstruct(x, y):
    flip, seen, rest, target = decode(x, y)
    atom = bool((score([BASIC], x)==target).all())
    ways = factorial(len(rest))//prod(factorial(c) for c in Counter(rest).values())
    j = len(seen)+1
    info, bank = (sampled(seen, rest, ways) if len(x)==16
                  else exact(seen+rest, x[j:], target[j:]))
    chosen, prior, ties = primary(x, target, flip, atom, info, bank)
    rival_model, native = rival(x, y, flip, atom, seen, rest, ways, info, bank)
    models = dict(start=BASIC, fixed=[LAWS[0],canonical(seen+rest)], conditional=chosen,
                  native=rival_model)
    if len(x) in (23,29):
        check(native['canonical']==1, 'ambiguous adaptive prefix')
        models['decoded'] = chosen
    return prior, native, models, ties


def validate(record, prefix, result):
    prior, native, choices, _ = result
    check(prefix==record['prefix'], 'prefix')
    check(digest(prior)==digest(record['prior']), 'conditional receipt')
    observed = record['native']
    check(len(observed['strata'])==6, 'native strata')
    for actual, expected in zip(observed['strata'], native['strata']):
        check(digest({k:actual[k] for k in expected})==digest(expected), 'native stratum')
    for k, v in native.items():
        if k!='strata':
            check(digest(observed[k])==digest(v), 'native '+k)
    check(digest({k:v['model'] for k,v in record['graphs'].items()})==digest(choices),
          'programs')


def run(root):
    cache, locks = {}, []
    stats = {s:Counter() for s in ('early','fixed','active')}
    for g in range(16):
        for kind in ('keep','invert','route','priority','pending'):
            d,_ = json.loads((Path(root)/f'{g}-{kind}.json').read_text())
            check(digest(d['early'])==d['lock'], 'early lock')
            for s, acc in stats.items():
                tape = d['fixed' if s=='early' else s]['tape']
                cap = 16 if s=='early' else len(tape['x'])
                check(cap in {'early':(16,), 'fixed':(32,), 'active':(23,29)}[s], 'cap')
                x,y = tape['x'][:cap],tape['y'][:cap]
                prefix = digest([x,y])
                if prefix not in cache:
                    cache[prefix] = reconstruct(x,y)
                    acc['distinct_prefixes'] += 1
                result = cache[prefix]
                validate(d['early'] if s=='early' else d[s]['late'], prefix, result)
                prior,native,models,ties = result
                locks.append([g,kind,s,prefix,digest(result)])
                acc.update(dict(records=1, installed=int(prior['installed']),
                                reversed=int(prior['flag']), native_complete=int(native['full_support']),
                                singleton=int(native['canonical']==1), conditional_rows=prior['size'],
                                native_rows=native['count'], equal_choices=int(models['native']==models['conditional']),
                                conditional_tied=int(ties is not None and ties[0]>1),
                                distinct_program_tie=int(ties is not None and ties[1]>1),
                                conditional_profiles=prior['profiles'], native_profiles=native['mock_rollouts'],
                                conditional_rank_checks=sum(r['checks'] for r in prior['strata'].values())))
                acc['largest_canonical_support'] = max(acc['largest_canonical_support'], native['canonical'])
    return dict(decisions=len(locks), distinct_prefixes=len(cache), phases=stats,
                digest=digest(locks), profiles=[digest(queries(n)) for n in (False,True)])


if __name__ == '__main__':
    print(json.dumps(run(sys.argv[1]), indent=2, sort_keys=True))
