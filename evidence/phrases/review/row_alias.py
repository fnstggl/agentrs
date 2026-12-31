"""Post hoc exact one-row ambiguity, using immutable evidence only."""
from collections import Counter, defaultdict
from fractions import Fraction
import numpy as np
from functools import lru_cache
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

if __package__:
    from . import phrase_bounds as base
else:
    import phrase_bounds as base

W = base.GLYPHS
FULL = frozenset(W)


def adjacent(m, block):
    return all(len(m[a]^m[b]) <= 4 for a,b in combinations(block, 2))


def completions(m):
    """Fix the other 23 rows. Each weight counts all latent covers and common sets."""
    groups = defaultdict(list)
    for block in combinations(W, 4):
        if adjacent(m, block):
            h = len(base.centers([m[j] for j in block]))
            if h:
                groups[block[0]].append((frozenset(block), h))

    @lru_cache(None)
    def ways(pool):
        if not pool:
            return 1
        return sum(w*ways(pool-block) for block,w in groups[min(pool)] if block <= pool)

    options = {i:Counter() for i in W}
    for rest in combinations(W, 3):
        if not adjacent(m,rest):
            continue
        centers = base.centers([m[j] for j in rest])
        outside = FULL.difference(rest)
        for i in sorted(outside):
            factor = ways(outside-{i})
            if factor:
                for u in centers:
                    for row in base.edits(u):
                        options[i][frozenset(row)] += factor
    assert all(o[frozenset(m[i])] == ways(FULL) > 0 for i,o in options.items())
    return options


def indexed(m):
    options = completions(m)
    rows = {}
    for i in W:
        choices = sorted(options[i], key=sorted)
        col = [sum(1 << p for p, row in enumerate(choices) if j in row) for j in range(25)]
        full = (1 << len(choices))-1
        rows[i] = (choices, [options[i][r] for r in choices], col, full)
    return rows


def matching(m, rows, mode, x, y, known=True):
    """Exact conjunction of prefix equalities, one independent bitset per candidate row."""
    live = {i: rows[i][3] for i in W}
    for word, answer in zip(x, y):
        a = b = u = v = 0
        for c, delta in zip(word, answer):
            outcomes = []
            for mask in range(4):
                values = [4]
                if mask & 1:
                    values.append(5-v)
                if mask & 2:
                    values.append(8-u-v)
                outcomes.append((min(values) if mode == 'optimal' else values[-1]) == delta)
            possible = {a,b,c}-{0}
            if not known:
                forward = c in m.get(b, ())
                inward = b in m.get(a, ()) and b in m.get(c, ())
                if not outcomes[forward+2*inward]:
                    for j in FULL-possible:
                        live[j] = 0
            for i in possible:
                cols, full = rows[i][2:]
                def permission(s,t):
                    if s == i:
                        return cols[t]
                    return full if t in m.get(s, ()) else 0
                pair = permission(b,c)
                triple = permission(a,b) & permission(c,b)
                ok = 0
                for bits, active in enumerate(outcomes):
                    if active:
                        ok |= (pair if bits&1 else ~pair) & (triple if bits&2 else ~triple)
                live[i] &= ok
            a,b,u,v = b,c,v,delta
    masks = {}
    for i in W:
        choices, weights, _, _ = rows[i]
        masks[i] = [(r,w) for j,(r,w) in enumerate(zip(choices,weights)) if live[i] >> j & 1]
        assert not known or any(r == m[i] for r,w in masks[i])
    return masks


def raw(v):
    return json.dumps(v,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def tape(path,locks):
    b = path.read_bytes()
    digest = lambda s:hashlib.sha256(s).hexdigest()
    locks[path.name] = digest(b)
    data = json.loads(gzip.decompress(b))
    assert [(u['g'],u['k']) for u in data] == [(g,k) for g in range(438800,438808) for k in base.ABCDE]
    for d in data:
        x,y = d['x'], d['y']
        assert digest(raw([x,y])) == d['sha'] and len(x) == len(y) == 32
        assert d['prices'] == {str(n):base.price(n) for n in (16,32)}
        assert all(len(w) == 28 and all(type(a) is int and 0 <= a <= 24 for a in w) for w in x)
        assert x[:2] == [[0]*28,[1]+[0]*27]
    return {(d['g'],d['k']):d for d in data}


def units(root,buyers,locks):
    data = {b:tape(Path(root)/('tapes-'+b+'.json.gz'),locks) for b in buyers}
    for g in range(438800,438808):
        m, _, sign, _ = base.fixture(g)
        rows = indexed(m)
        for k in ('Optimal','Suffix'):
            for b in buyers:
                t = data[b][g,k]
                x = t['x']
                y = [[sign*q for q in a] for a in t['y']]
                mode = k.lower()
                assert y == [base.quote((mode,m,1), w) for w in x]
                for n in (16,32):
                    viable = matching(m,rows,mode,x[:n],y[:n])
                    other = 'optimal' if mode == 'suffix' else 'suffix'
                    rival = matching(m,rows,other,x[:n],y[:n],False)
                    yield b,g,mode,n,m,viable,rival,x[:n],y[:n]


def fast(mode, table, words):
    """Whole free runs. Every program feeds back its own values throughout each word."""
    x = np.asarray(words, dtype=np.int16).T
    h = np.zeros((len(table),len(words)),dtype=np.int16)
    prev = h
    a = b = np.zeros(x.shape[1],dtype=np.int16)
    z = []
    for c in x:
        pair = table[:,b,c]
        inward = table[:,a,b] & table[:,c,b]
        p = np.where(pair, 5-prev, 4)
        t = np.where(inward, 8-prev-h, 4)
        cur = np.minimum(p,t) if mode == 'optimal' else np.where(inward,t,p)
        assert cur.min() >= 1 and cur.max() <= 4
        z.append(cur.astype(np.uint8))
        h,prev,a,b = prev,cur,b,c
    return np.stack(z,axis=2).reshape(len(table),-1)


def board(m):
    a = np.zeros((25,25), bool)
    for i, r in m.items():
        a[i,list(r)] = True
    return a


def errors(mode, m, options, x, y, goals, reference):
    sequences = [(i,r) for i in W for r,_ in options[i] if r != m[i]]
    origin = board(m)
    batches = []
    for u in range(0,len(sequences),512):
        chunk = sequences[u:u+512]
        tables = np.repeat(origin[None,:,:],len(chunk),axis=0)
        for j,(i,r) in enumerate(chunk):
            tables[j,i] = False
            tables[j,i,list(r)] = True
        check = fast(mode,tables,x)
        assert np.all(check == np.asarray(y).reshape(1,-1))
        batches.append(fast(mode,tables,goals))
    predictions = {}
    if batches:
        predictions.update(zip(sequences,np.concatenate(batches)))
    for i in W:
        predictions[i,frozenset(m[i])] = reference
    return predictions


def posterior(options, predictions):
    """Exact row-specific Bayes error numerator and denominator in position counts."""
    items = [(predictions[i,r], weight) for i,r,weight in options]
    size = sum(v for _,v in items)
    assert size < 2**30
    if len(items) == 1:
        return 0,size
    outputs = np.stack([a for a,_ in items])
    weights = np.asarray([v for _,v in items],dtype=np.int32)
    right = np.zeros(outputs.shape[1],np.int32)
    for z in range(1,5):
        right = np.maximum(right,weights @ (outputs == z))
    return int((size-right).sum()),size


def read(t):
    b,g,mode,n,m,viable,rival,x,y = t
    other = 'optimal' if mode == 'suffix' else 'suffix'
    goal = list(base.goals(g))
    def reference(rule):
        return np.asarray([base.quote((rule,m,1),w) for w in goal],dtype=np.uint8).ravel()
    true = reference(mode)
    alternatives = errors(mode,m,viable,x,y,goal,true)
    others = errors(other,m,rival,x,y,goal,reference(other))
    equal = [any(r == m[i] for r,w in rival[i]) for i in W]
    assert len(set(equal)) == 1
    if equal[0]:
        assert y == [base.quote((other,m,1),w) for w in x]
    results = {}
    for label, bank, pred in [('same',viable,alternatives),('other',rival,others)]:
        missed = Counter()
        witness = None
        rows = []
        worst = -1
        for i in W:
            if not bank[i]:
                continue
            group = [(i,r,w) for r,w in bank[i]]
            if label == 'same' and len(group) > 1:
                num, size = posterior(group,pred)
                rows.append([i, len(group)-1, num, size])
            for j,r,w in group:
                if r == m[i] and (label == 'same' or i != 1):
                    continue
                q = int(np.sum(pred[i,r] != true))
                missed[q] += 1
                if q > worst:
                    worst = q
                    if r == m[i]:
                        short = base.policy_word(m)
                    else:
                        short = [i,min(m[i]^r)]
                    rn = mode if label == 'same' else other
                    p = dict(m)
                    p[i] = set(r)
                    one = base.quote((mode,m,1),short)
                    two = base.quote((rn,p,1),short)
                    assert one != two
                    witness = [i,sorted(m[i]-r),sorted(r-m[i]),short,one,two]
        val = dict(count=sum(missed.values()), divergent=sum(missed.values())-missed[0],
                   max_disagreement=max(worst,0), witness=witness)
        if label == 'same':
            val['conditional'] = rows
        else:
            val['unchanged_matrix'] = equal[0]
        results[label] = val
    return dict(group=g, **results)


def pair_limits(root,buyers,locks):
    """Direct measured lower error for maps from the same paid tape on paired labels."""
    limits = {}
    for b in buyers:
        records = tape(Path(root)/('tapes-'+b+'.json.gz'),locks)
        for n in (16,32):
            collisions = []
            for g in range(438800,438808):
                p,q = records[g,'Optimal'],records[g,'Suffix']
                if raw([p[k][:n] for k in ('x','y')]) != raw([q[k][:n] for k in ('x','y')]):
                    continue
                m,_,sign,_ = base.fixture(g)
                loss = sum(a != c for w in base.goals(g) for a,c in zip(
                    base.quote(('optimal',m,sign),w),base.quote(('suffix',m,sign),w)))
                collisions.append([g,loss])
            misses = sum(d for _,d in collisions)
            limits[f'{b}-{n}'] = dict(pairs=collisions,minimum_misses=misses,
                       disjoint_service=sum(d > 2*(5632//20) for _,d in collisions),total=16*5632)
    return limits


def audit(root,buyers):
    locks = {}
    entries = defaultdict(list)
    totals = {}
    for item in units(root,buyers,locks):
        b,g,k,n = item[:4]
        entries[f'{b}-{k}-{n}'].append(read(item))
    for key,units_ in entries.items():
        z = Counter()
        costs = []
        for u in units_:
            for name in ('same','other'):
                d = u[name]
                z[name+'_cases'] += int(d['count'] > 0)
                z[name+'_count'] += d['count']
                z[name+'_diverge'] += d['divergent']
                z[name+'_worst'] = max(z[name+'_worst'], d['max_disagreement'])
            rows = u['same']['conditional']
            z['affected_rows'] += len(rows)
            z['residual_uncertainty'] += sum(num > 0 for _,_,num,size in rows)
            costs.extend(Fraction(num,size) for _,_,num,size in rows)
            z['policy_aliases'] += int(u['other']['unchanged_matrix'])
        z['mean_conditional_error'] = float(sum(costs)/(8*24*5632))
        z['max_conditional_error'] = float(max(costs, default=0)/5632)
        totals[key] = z
    return dict(inputs=locks, totals=totals, cases=entries, pairs=pair_limits(root,buyers,locks))


if __name__ == '__main__':
    print(raw(audit('phrases',sys.argv[1:] or ('uniform','isolate','tour','resolve'))).decode())
