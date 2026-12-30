"""Independent traffic receipt verifier. No buyer, fitter or compiler imports.

Replays the paid history and checks experimental coverage, compatible projection
and composition counts, exported tree semantics and both cold head scores.
Cannot certify hidden queries, compute times or network provenance.
"""
from functools import lru_cache
from itertools import combinations, product
import json
import numpy as np
from .traffic import episode, KINDS
from .verify import integer, require, parse


def _eval(tree, bits, depth=0):
    if type(tree) is int:
        require(0 <= tree < 15, 'sensor')
        return (bits >> tree) & 1
    require(depth < 64 and type(tree) is list and tree and tree[0] in ('!', '&', '|', '^')
            and len(tree) == (2 if tree[0] == '!' else 3), 'invalid expression')
    u = _eval(tree[1], bits, depth+1)
    if tree[0] == '!':
        return 1-u
    v = _eval(tree[2], bits, depth+1)
    return {'&': np.bitwise_and,
            '|': np.bitwise_or, '^': np.bitwise_xor}[tree[0]](u, v)


def _floor(z, y):
    _, j = np.unique(z, return_inverse=True)
    return int(np.minimum(np.bincount(j, weights=y), np.bincount(j, weights=1-y)).sum())


@lru_cache(None)
def _codes(k):
    """All disjoint binary compositions, retaining only essential operands."""
    mask = (1 << (1 << k))-1

    @lru_cache(None)
    def generate(cols):
        if len(cols) == 1:
            a = sum(1 << t for t in range(1 << k) if (t >> min(cols)) & 1)
            return {a, mask ^ a}
        out = set()
        for w in range(1,len(cols)):
            for left in combinations(cols,w):
                if min(cols) not in left:
                    continue
                for a in generate(frozenset(left)):
                    for b in generate(cols.difference(left)):
                        # With both signs present, conjunction and XOR close
                        # under negation to give all ten essential functions.
                        out.update((a & b, mask ^ (a & b), a ^ b))
        return out
    return np.array(sorted(generate(frozenset(range(k)))))


def _counts(z, y):
    result = np.zeros(len(y)+1, int)
    for k in range(1,5):
        cols = np.array(list(combinations(range(15),k)))
        cells = ((z[None,:,None] >> cols[:,None,:]) & 1) @ (1 << np.arange(k))
        labels = np.asarray(y)
        want = np.bitwise_or.reduce((1 << cells[:,:8])*labels[:8], axis=1)
        avoid = np.bitwise_or.reduce((1 << cells[:,:8])*(1-labels[:8]), axis=1)
        codes = _codes(k)
        row, code = np.where((codes & (want|avoid)[:,None] == want[:,None])
                             & ((want & avoid)==0)[:,None])
        c = codes[code]
        result[8] += len(c)
        for i in range(8,32):
            good = ((c >> cells[row,i]) & 1) == y[i]
            c, row = c[good], row[good]
            result[i+1] += len(c)
    return result


def audit(rows, seeds, policies):
    seeds, policies = tuple(seeds), tuple(policies)
    missing = set(product(seeds, KINDS, policies))
    require(missing and len(missing) == len(seeds)*len(KINDS)*len(policies)
            and set(policies) <= {'fixed', 'learned', 'contrast'}, 'grid')
    pilot = set(seeds) == {0, 1} and policies == ('fixed',)
    rankers = {'fixed'} if pilot else {'fixed', 'live', 'shuffled'}
    base = {a+s for a in rankers | {'single', 'pool'} for s in ('', '_32')}
    extra = {a+s for a in ('weave', 'flat', 'scramble') for s in ('', '_32')}
    has_extra = True if 'contrast' in policies else False if pilot else None
    ranks = {a+s for a in rankers for s in ('', '_32')}
    x = np.asarray(list(product(range(4), repeat=6)))
    bits = sum((x[:, i] == x[:, j]).astype(int) << k
               for k, (i, j) in enumerate(combinations(range(6), 2)))
    _, reps, rev = np.unique(bits, return_index=True, return_inverse=True)
    require(len(reps) == 187, 'partition space')
    masks = np.array([sum(1 << j for j in c) for w in range(1, 5)
                      for c in combinations(range(15), w)])
    decisions, exports = {}, {}
    total = 0
    for r in rows:
        seed, k, policy = integer(r['seed']), r['kind'], r['buy']
        key = seed, k, policy
        require(key in missing, 'duplicate or outside grid')
        missing.remove(key)
        X, target, first = episode(k, seed)
        require(np.array_equal(X, x) and np.array_equal(target[reps][rev], target), 'host mismatch')
        ids, y = list(map(integer, r['ids'])), list(map(integer, r['y']))
        require(len(ids) == len(set(ids)) == 32 and ids[:8] == first and min(ids) >= 0
                and max(ids) < len(bits) and target[ids].tolist() == y, 'purchases')
        units = sum(2+len(x[i]) for i in ids)
        require(units == integer(r['units']) and len(r['log']) == 24, 'price')
        total += units
        raw = np.ones(len(x), bool)
        raw[ids] = False
        new = raw.copy()
        new[np.isin(bits, bits[ids])] = False
        novel = reps[new[reps]]
        require(len(novel) == integer(r['remaining']) == 156, 'unseen partition count')
        if has_extra is None:
            has_extra = 'plausible' in r
        arms = base | extra if has_extra else base
        if has_extra:
            a, b = map(integer, r['plausible'])
            exact = _counts(bits[ids], y)
            require(a == exact[16] and b == exact[32], 'composition counts')
            if policy == 'contrast':
                counts = [integer(t[2]) for t in r['log']]
                require(counts == exact[8:32].tolist(),
                        'composition trace')
        require(set(r['trees']) == set(r['scores']) == arms and set(r['diagnosis']) == ranks, 'arms')
        ok = np.ones(len(masks), bool)
        for n, i in enumerate(ids, 1):
            if n > 8:
                j, p, count = r['log'][n-9]
                require(integer(j) == i == reps[rev[i]] and type(p) in (int, float) and 0 <= p <= 1
                        and (policy == 'contrast' or integer(count) == int(ok.sum())), 'probe or compatible count')
                prefix = policy, tuple(ids[:n-1]), tuple(y[:n-1])
                require(decisions.setdefault(prefix, (i,p,count)) == (i,p,count), 'divergent prefix')
            for a in ids[:n-1]:
                if target[i] != target[a]:
                    ok &= (masks & (bits[i] ^ bits[a])) != 0
            if n in (16,32):
                for arm in arms:
                    if arm.endswith('_32') != (n == 32):
                        continue
                    prefix = arm, tuple(ids[:n]), tuple(y[:n])
                    t = r['trees'][arm]
                    require(exports.setdefault(prefix, t) == t, 'divergent export')
                    if arm in ranks:
                        ports, floor, count = r['diagnosis'][arm]
                        require(1 <= len(ports) <= 4 and sorted(set(ports)) == ports
                                and all(0 <= integer(j) < 15 for j in ports), 'bad projection')
                        mask = sum(1 << j for j in ports)
                        require(mask in masks[ok] and integer(count) == int(ok.sum())
                                and integer(floor) == _floor(bits[reps] & mask, target[reps]), 'diagnosis')
                        require(_floor(bits[reps] & mask, _eval(t, bits[reps])) == 0, 'unreported sensor')
        for arm, t in r['trees'].items():
            z = _eval(t, bits)
            floor = _floor(z[reps], target[reps])
            got = []
            for n in (16,32):
                if n == 16 and arm.endswith('_32'):
                    got.append(None)
                    continue
                ix = ids[:n]
                votes = [sum(2*b-1 for i,b in zip(ix, y[:n]) if z[i] == group) for group in (0,1)]
                right = (np.asarray(votes)[z] > 0) == target
                got.append([int(right[novel].sum()), int(right[raw].sum()), bool(right[ix].all()), floor])
            require(json.dumps(got) == json.dumps(r['scores'][arm]), 'score mismatch '+str((key,arm)))
    require(not missing, 'incomplete grid')
    return dict(rows=total//256, purchases=total//8, units=total)


if __name__ == '__main__':
    from pathlib import Path
    for name, seeds, policies in [('pilot',range(2),['fixed']),
                                  ('development',range(50,66),['learned','fixed']),
                                  ('v2',range(50,66),['contrast']),
                                  ('cross',range(50,66),['learned','fixed'])]:
        with Path(__file__).with_name('streams').joinpath(name+'.jsonl').open() as f:
            rows = list(map(parse, f))
            print(name, audit(rows, seeds, policies))
            if name == 'development':
                original = {(r['seed'],r['kind'],r['buy']):r for r in rows}
            if name == 'cross':
                for r in rows:
                    baseline = original[r['seed'],r['kind'],r['buy']]
                    for field, item in baseline.items():
                        if field in ('trees','scores'):
                            require(len(r[field]) == len(item)+6 and all(r[field][a] == t
                                    for a,t in item.items()), 'changed baseline')
                        else:
                            require(r[field] == item, 'changed prior run')
