"""Exact conditioning on a supplied first walk and purchase tape."""
import base64
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
import json
import lzma
from math import gcd
from pathlib import Path
from random import Random


def genie(h):
    """The side information is the first generated path, fixed before viewing outcomes."""
    r = Random(47218060+h)
    path = [r.randrange(12)]
    for _ in range(15):
        path.append(max(0, min(11, path[-1]+r.randrange(3)-1)))
    return path


def column(a, b):
    return (((7 << a) | (7 << b)) >> 1) & 4095


def halves(first, start, stop):
    """Integer multiplicities for all unnormalized clipped subwalks on [start, stop)."""
    def step(i, old, bits, mass, left):
        if i == stop:
            yield bits, left, old, mass
            return
        for new in range(max(0, old-1), min(12, old+2)):
            w = mass << int(new == old and new in (0,11))
            yield from step(i+1, new, bits | (column(first[i], new) << (12*i)), w, left)
    for h in range(12):
        yield from step(start+1, h, column(first[start], h) << (12*start), 1, h)


def reading(bits, mode, word):
    mask = sum(((bits >> t) & 1) << i for i, t in enumerate(word))
    return (mask & ~(mask << 1) if mode else mask).bit_count()


def opening(first, prefix, split=8):
    """Meet at one transition on the seven isolated replies, retaining exact multiplicity."""
    assert len(prefix) == 8 and prefix[0] == [[192]*32, 0]
    assert all(w[1::2] == [192]*16 for w, y in prefix[1:])
    target = tuple(y for w, y in prefix[1:])
    index = defaultdict(list)
    rows = [w[::2] for w, _ in prefix[1:]]
    def sig(bits):
        return tuple(sum((bits >> t) & 1 for t in row) for row in rows)
    for bits, _, end, mass in halves(first, 0, split):
        index[sig(bits)].append((bits, end, mass))
    found = Counter()
    for bits, start, _, mass in halves(first, split, len(first)):
        key = tuple(t-x for t, x in zip(target, sig(bits)))
        for a, stop, m in index.get(key, ()):
            if abs(start-stop) <= 1:
                w = (m*mass) << int(start == stop and start in (0,11))
                found[a | bits] += w
    return found


def hypotheses(candidates, suffix):
    found = {}
    for mask, weight in candidates.items():
        for mode in (0, 1):
            if all(reading(mask, mode, word) == y for word, y in suffix):
                found[mask, mode] = weight
    return found


@lru_cache(1)
def archive(root, h):
    payload = (root / f'pilot-{h}.xz.b64').read_bytes().strip()
    raw = lzma.decompress(base64.b64decode(payload, validate=True))
    paths = {}
    for line in raw.splitlines():
        r = json.loads(line)
        assert r['group']==h and r['kind'] not in paths
        paths[r['kind']] = r['paths']
    assert set(paths) == {'keep', 'code', 'dose', 'recovery'}
    return paths


def record(root, h, label, buyer, exact=False):
    if (root / f'pilot-{h}.xz.b64').is_file():
        d = archive(root,h)[label][buyer]
        return d['exact'] if exact else d
    stem = 'exact' if exact else 'path'
    p = root / f'{stem}-{h}-{label}-{buyer}.json'
    d = json.loads(p.read_text())
    assert (d['group'], d['kind'], d['buyer']) == (h, label, buyer)
    return d


def load(root, h, label, buyer):
    tape = record(root,h,label,buyer)['paid']
    assert len(tape) == 32
    rows = tape[:16]
    assert rows[0][0] == [192]*32 and rows[0][1] in (0,64)
    flip = rows[0][1] == 64
    normalized = [[w, 64-y if flip else y] for w, y in rows]
    assert all(len(w)==32 and all(type(t) is int and 0 <= t <= 192 for t in w)
               and type(y) is int and 0 <= y <= 32 for w, y in normalized)
    later = [w for w, _ in tape[16:]]
    assert all(len(w) == 32 and all(type(t) is int and 0 <= t < 192 for t in w) for w in later)
    r = Random(f'strip/{h}/late')
    assert later == [[r.randrange(192) for _ in range(32)] for _ in range(16)]
    return normalized, later, flip


def sets(root):
    for h in range(8):
        for buyer in ('active','coded','passive'):
            old, _, positive = load(root,h,'keep',buyer)
            code, _, reversed_head = load(root,h,'code',buyer)
            assert not positive and reversed_head
            material = sum(column(5,5) << (12*x) for x in range(16))
            assert all(reading(material,0,w) == y for w,y in old + code)
        materials = [(label, buyer, *load(root,h,label,buyer))
                     for label in ('dose','recovery') for buyer in ('active','coded','passive')]
        prefix = materials[0][2][:8]
        assert all(rows[:8]==prefix and not flip and later==materials[0][3]
                   for _, _, rows, later, flip in materials)
        base = opening(genie(h), prefix)
        for label, buyer, rows, later, _ in materials:
            post = hypotheses(base, rows[8:])
            assert post
            yield h, label, buyer, len(base), post, later


WORDS = 192**48
SLOT = 368
assert (1 << SLOT) > WORDS


@lru_cache(None)
def agree(x, y, both, mode, other):
    """Number of independent 48-pulse words producing equal final counts."""
    # Each of a,b,c,d encodes a count polynomial in base 2**SLOT, with
    # exponent t + (reading_1 - reading_2). All shifts are nonnegative.
    # State order is previous hit pair 00, 10, 01, 11.
    miss = 192 - x - y - both
    a, b, c, d = 1, 0, 0, 0
    for _ in range(48):
        a, b, c, d = (
            miss * ((a + b + c + d) << SLOT),
            x * (((a + c) << (2*SLOT)) + ((b + d) << ((2-mode)*SLOT))),
            y * ((a + b) + ((c + d) << (other*SLOT))),
            both * ((a << SLOT) + (b << ((1-mode)*SLOT))
                    + (c << ((1+other)*SLOT)) + (d << ((1+other-mode)*SLOT))),
        )
    return ((a+b+c+d) >> (48*SLOT)) & ((1 << SLOT)-1)


def collision_minimum(k, total, labels):
    """Smallest sum of squared integer votes when the largest vote is k."""
    q, r = divmod(total-k, labels-1)
    return k*k + (labels-1)*q*q + r*(2*q+1)


def interval(weights, row_sums, labels):
    """Exact lower and upper bounds on Bayes success, over independent words."""
    total = sum(weights)
    low = F(max(row_sums), total*WORDS)
    if 2*max(weights) >= total:
        return low, low
    unit = gcd(*weights)
    collision = sum(w*s for w,s in zip(weights,row_sums))
    scale = WORDS*unit*unit
    n = total//unit
    labels = min(labels, len(weights))
    lo, hi = (n+labels-1)//labels, n
    while lo+1 < hi:
        k = (lo+hi)//2
        if collision_minimum(k,n,labels)*scale <= collision:
            lo = k
        else:
            hi = k
    a = collision_minimum(lo,n,labels)*scale
    b = collision_minimum(hi,n,labels)*scale
    assert a <= collision <= b
    high = (lo + F(collision-a, b-a))/n
    assert low <= high <= 1
    return low, high


def assess(post, later):
    atoms = list(post)
    masks = [m for m, _ in atoms]
    modes = [s for _, s in atoms]
    area = list(map(int.bit_count, masks))
    weights = list(post.values())
    total = sum(weights)
    ids = [tuple(reading(m,s,w) for w in later) for m,s in atoms]
    cells = defaultdict(list)
    for i, reply in enumerate(ids):
        cells[reply].append(i)
    all_values = [w*WORDS for w in weights]
    local = all_values.copy()
    for i, (bits, mode) in enumerate(atoms):
        for j in range(i):
            both = (bits & masks[j]).bit_count()
            a, b = area[i]-both, area[j]-both
            k, m = mode, modes[j]
            if k > m or (k == m and a > b):
                a,b,k,m = b,a,m,k
            # For two dose rules, common hits cancel just like common misses.
            value = agree(a,b,both if m else 0,k,m)
            p, q = value * weights[j], value * weights[i]
            all_values[i] += p
            all_values[j] += q
            if ids[i] == ids[j]:
                local[i] += p
                local[j] += q
    early = interval(weights, all_values, 25 if all(modes) else 49)
    later_lo = later_hi = F(0)
    for bucket in cells.values():
        sub = [weights[i] for i in bucket]
        sums = [local[i] for i in bucket]
        labels = 25 if all(modes[i] for i in bucket) else 49
        a,b = interval(sub, sums, labels)
        later_lo += a*sum(sub)
        later_hi += b*sum(sub)
    late = later_lo/total, later_hi/total
    assert early[0] <= late[1]
    gap = max(F(0), late[0]-early[1]), late[1]-early[0]
    return dict(mass=total, modes=sorted(set(modes)), profiles=len(atoms), cells=len(cells)), (*early,*late,*gap)


def outward(values, precision=8):
    scale = 10**precision
    return [((x*scale).__floor__() if i%2==0 else (x*scale).__ceil__())/scale
            for i,x in enumerate(values)]


def run(root):
    by = defaultdict(list)
    result = []
    for h,label,buyer,n,post,later in sets(root):
        row, values = assess(post,later)
        result.append(dict(h=h, label=label, buyer=buyer, opening=n, **row, bounds=outward(values)))
        by[buyer].append(values)
        by[buyer+'_'+label].append(values)
    means = {k:outward([sum(col)/len(v) for col in zip(*v)]) for k,v in sorted(by.items())}
    return dict(order=['early_lo','early_hi','late_lo','late_hi','possible_gain_lo','possible_gain_hi'],
                means=means, rows=result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    import sys
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
    print(json.dumps(run(root),sort_keys=True,separators=(',',':')))
