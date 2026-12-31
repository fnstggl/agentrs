"""Independent integer checks of the public averaging experiment. No pilot buyer or learned models."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
from math import comb, factorial
from random import Random

WIRE = tuple(range(27))
N = factorial(27)//(6**13)
CLASSES = ('Flat', 'Flip', 'Tap', 'Drop', 'Carry')


def tree(order):
    assert sorted(order) == list(WIRE)
    triples = [tuple(sorted(order[i:i+3])) for i in range(0, 27, 3)]
    return tuple(sorted(tuple(sorted(triples[i:i+3])) for i in (0, 3, 6)))


def drop(v, blocks):
    return sum(sum(sum(v[k] for k in t)//3 for t in block)//3 for block in blocks)//3


def meter(kind, key, sign, words):
    """Carry via prefix sums, with no persistent internal states."""
    if kind in ('Flat', 'Flip'):
        out = [sum(v)//27 for v in words]
    elif kind == 'Tap':
        out = [(sum(v)+v[key]-v[0])//27 for v in words]
    elif kind == 'Drop':
        out = [drop(v, key) for v in words]
    else:
        assert kind == 'Carry'
        a = [0]*27
        total = [0]
        for v in words:
            a = [x+y for x, y in zip(a, v)]
            total.append(drop(a, key))
        out = [n-m for m, n in zip(total, total[1:])]
    return [7-v if sign else v for v in out]


def price(n):
    return dict(actions=n*(1+9*4+1), submitted=n*9*4, settings=n*27*4,
                replies=4*n, resets=n, requests=n)


def pack(u):
    a = []
    for x in u:
        assert len(x) == 27 and all(type(i) is int and 0 <= i <= 7 for i in x)
        for j, (lo, mid, hi) in enumerate(zip(*[iter(x)]*3)):
            a.append((((j*8)+hi)*8+mid)*8+lo)
    return a


def offset(i, j, a):
    d = [0]*27
    d[i], d[j] = a, -a
    return d


def compare(u, v, a):
    return [3+t for t in offset(u, v, a)]


def reconstruct(reply):
    """Constructive bound. Only exercised on synthetic examples, never the study draws."""
    used = 0

    def call(u):
        nonlocal used
        assert len(u) == 4 and len(pack(u)) == 36
        used += 1
        y = reply(u)
        assert len(y) == 4 and all(type(z) is int and 0 <= z <= 7 for z in y)
        return y

    def normal(u):
        return [7-y if sign else y for y in call(u)]

    sign = call([[0]*27]*4)[0] == 7
    assert normal([[i]*27 for i in (1, 2, 3, 4)]) == [1, 2, 3, 4]
    zero = [0]*27
    w = [2]+[3]*26
    code = [n for a in range(13) for n in (a, 31-a)]
    bits = [[3]+[2 if n >> b & 1 else 4 for n in code] for b in range(5)]
    d = normal([w, [4]+[3]*26, compare(1, 0, 3), compare(2, 1, 3)])
    if d[0] == 3:
        z = normal(bits[:4])+normal(bits[4:]+[zero]*3)[:1]
        j = 1+code.index(sum((y == 2) << b for b, y in enumerate(z)))
        return 'Tap', j, sign, used
    carry = d[1] == 4
    if carry:
        order = list(WIRE)
        first = [d[2] == 3, d[2]+d[3] == 6]
    else:
        order = [1, 0]+list(WIRE[2:])
        first = [d[2] == 3, d[3] == 3]

    def batch(queries):
        ds = [offset(j, anchor, scale) for anchor, j, scale in queries]
        words = [[3+x-y for x, y in zip(cur, prev)] for cur, prev in
                 zip(ds, ([zero]+ds) if carry else [zero]*4)]
        y = normal(words)
        z = [sum(y[:t+1])-3*t if carry else y[t] for t in range(4)]
        assert set(z) <= {2, 3}
        return [q == 3 for q in z]

    def partition(parts, scale, known):
        # One omitted comparison per star is recoverable from the known size.
        pending = [(p[0], j, scale) for p in parts for j in p[1:-1] if j not in known]
        assert len(pending) % 4 == 0
        for i in range(0, len(pending), 4):
            todo = pending[i:i+4]
            for (_, j, _), hit in zip(todo, batch(todo)):
                known[j] = hit
        take, rest = [], []
        for p in parts:
            row = [p[0]]+[j for j in p[1:-1] if known[j]]
            if len(row) < 3*scale:
                row.append(p[-1])
            assert len(row) == 3*scale
            take.append(row)
            rest.append([i for i in p if i not in row])
        return take, rest

    # Complete the first coarse star with one fine test in its spare slot.
    root = order[0]
    known = dict(zip(order[1:3], first))
    for i in range(3, 23, 4):
        peers = order[i:i+4]
        known.update(zip(peers, batch([(root, j, 3) for j in peers])))
        if sum(known.values()) > 8:
            return 'Flip' if sign else 'Flat', None, sign, used
    j = next(j for j in order[1:23] if known[j])
    y = batch([(root, q, 3) for q in order[23:26]]+[(root, j, 1)])
    known.update(zip(order[23:26], y[:3]))
    a, rest = partition([order], 3, known)
    b, c = partition(rest, 3, {})
    p, rest = partition(a+b+c, 1, {j: y[-1]})
    q, r = partition(rest, 1, {})
    return ('Carry' if carry else 'Drop', tree(sum((x+y+z for x, y, z in zip(p, q, r)), [])),
            sign, used)


def realize(state):
    """Request a particular 13-trit state, bottom first, with root output zero."""
    targets = [0]
    for rs in (state[12:], state[9:12], state[:9]):
        targets = [z for y, r in zip(targets, rs) for z in (y+r, y, y)]
    return targets


def distinguish(p, q):
    def path(a, b):
        return a[b]+3*a[9+b//3]+9*a[12]
    b = next(b for b in range(9) if path(p, b) != path(q, b))
    winner = int(path(p, b) < path(q, b))
    a = [p, q][winner]
    v = [0]*27
    v[3*b] = 3-a[b]
    sibling = 3*(b//3)+(b+1)%3
    v[3*sibling:3*sibling+3] = [2-a[9+b//3]]*3
    other = (b//3+1)%3
    v[9*other:9*other+9] = [2-a[12]]*9
    return v, winner


def fixed_probabilities(m, rem):
    """Probabilities that every one of m random triples has a given residue."""
    good = Counter(tuple(z.count(i) for i in range(3)) for z in product(range(3), repeat=3)
                   if sum(z) % 3 == rem)
    counts = {(0, 0, 0): 1}
    for _ in range(m):
        more = Counter()
        for (a, b, c), n in counts.items():
            for (x, y, z), w in good.items():
                more[a+x, b+y, c+z] += n*w
        counts = more
    return {k: Fraction(v, comb(3*m, k[0])*comb(3*m-k[0], k[1])) for k,v in counts.items()}


def information():
    p0 = fixed_probabilities(9, 0)
    p2 = fixed_probabilities(9, 2)
    mid = max(fixed_probabilities(3, 2).values())
    rare, argmax = max((min(p0.get(k, 0), v*mid), k) for k, v in p2.items())
    def bound(m):
        return min(1, float(Fraction(2**m, N)+m*rare))
    one = N//comb(26, 2)
    return dict(trees=N, minimum_states=3**13, minimum_binary_bits=(3**13-1).bit_length(),
                shared_triple=one, adaptive_frames_lower=(one-1).bit_length(),
                middle=str(mid), rare=str(rare), one_maximizing_count=argmax,
                fixed_success_upper={m: bound(m) for m in (52, 56, 59, 60)},
                fixed52_then_adaptive4_upper=float(Fraction(2**52*3**4, N)+52*rare),
                prices={i: price(i) for i in (5, 15, 16, 17, 21, 23, 24, 32)})


def collision(tab):
    """Any deterministic readout of the initial Flat integer, then the restricted head."""
    size = sum(tab.values())
    modes = sum(max(tab.get((z, y), 0) for y in range(8)) for z in range(8))
    direct = sum(n for (z, y), n in tab.items() if z == y)
    invert = sum(n for (z, y), n in tab.items() if z+y == 7)
    return dict(total=size, arbitrary=size-modes, allowed=size-max(direct, invert),
                direct=size-direct, inverted=size-invert)


def iid_rows():
    """Population of one iid frame, counting all 8**27 assignments."""
    node = {(z, z): 1 for z in range(8)}
    for _ in range(3):
        t = {(0, 0): 1}
        for j in range(3):
            acc = defaultdict(int)
            for (s, d), n in t.items():
                for (u, q), k in node.items():
                    acc[s+u, (d+q)//(3 if j == 2 else 1)] += n*k
            t = acc
        node = t
    drop_tab = Counter()
    for (s, q), n in node.items():
        drop_tab[s//27, q] += n
    others = Counter({0: 1})
    for _ in range(25):
        z = Counter()
        for s, n in others.items():
            for i in range(8):
                z[s+i] += n
        others = z
    tap = Counter()
    for s, n in others.items():
        for x0, xj in product(range(8), repeat=2):
            tap[(s+x0+xj)//27, (s+2*xj)//27] += n
    return dict(Tap=collision(tap), Drop=collision(drop_tab), Carry_first=collision(drop_tab))


def recordings(g):
    r = Random(200000+g)
    for i in range(128):
        u = []
        for j in range(12):
            if i < 64 or j == 0:
                u.append([r.randrange(8) for _ in WIRE])
            else:
                u.append([min(7, max(0, v+r.choice((-1, 0, 1)))) for v in u[-1]])
        yield u


def check_public():
    # The only production calls. No recorded buyer tapes or fitted programs are inputs.
    from pyramid import host, port
    for n in range(33):
        assert price(n) == port.prices(n)
    result = []
    for g in range(412900, 412908):
        r = Random(g)
        wire = list(WIRE)
        r.shuffle(wire)
        j, flip = r.randrange(1, 27), r.getrandbits(1)
        b = tree(wire)
        goals = list(recordings(g))
        assert goals == host.goals(g)
        for u in goals:
            assert pack(u) == port.pack_word(u)
            assert u == port.unpack(pack(u), 12)
        for kind, key, sign in zip(CLASSES, (None, None, j, b, b), (0, 1, flip, flip, flip)):
            env = host.world(g, kind)
            assert env[1] == sign and env[0]['kind'] == ('flat' if key is None else kind.lower())
            if kind in ('Drop', 'Carry'):
                assert tree(env[0]['order']) == b
            if kind == 'Tap':
                assert env[0]['tap'] == j
            tab = Counter()
            first = {}
            witness = None
            for i, u in enumerate(goals):
                y = meter(kind, key, sign, u)
                assert y == host.evaluate(env, u)
                for t, (v, target) in enumerate(zip(u, y)):
                    z = sum(v)//27
                    tab[z, target] += 1
                    before = first.setdefault(z, (i, t, target))
                    if before[-1] != target and witness is None:
                        witness = [z, before, (i, t, target)]
            assert bool(witness) == (key is not None)
            result.append(dict(g=g, k=kind, errors=collision(tab), collision=witness))
    return result


def synthetic(n=48):
    r = Random(89527)
    devices = [('Flat', None, 0), ('Flip', None, 1)]
    devices += [('Tap', j, s) for j in range(1, 27) for s in (0, 1)]
    for _ in range(n):
        b = tree(r.sample(WIRE, 27))
        devices.extend((kind, b, s) for kind in ('Drop', 'Carry') for s in (0, 1))
    counts = Counter()
    for device in devices:
        law, key, sign, units = reconstruct(lambda u: meter(*device, u))
        assert (law, key, sign) == device
        counts[law, units] += 1
    return [[k, m, v] for (k, m), v in sorted(counts.items())]


def main():
    print(json.dumps(dict(info=information(), iid=iid_rows(), examples=synthetic(),
                          public=check_public()), sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
