"""Compose local uncertainty in a coupled report matcher."""
from itertools import combinations
from functools import lru_cache
import numpy as np
from bookflow.compile import Emitter
from .linkage import compile_match, prepare, decode, check, LEVELS

# Block ordering keeps the valid direct proposals in the first 36 rows.
MOVES = tuple((a, b, flags) for flags in (1, 2, 3) for a, b in combinations(range(9), 2))
A, B, F = np.array(MOVES).T
SCALE = 400
CUT = round(9*np.log(2.5)*SCALE)


def alternatives(spec):
    n = 36 if spec[0] == 'direct' else 108
    return A[:n], B[:n], F[:n]


def effect(spec, rows):
    """Base log odds and change from each allowed exchange on every record."""
    law, p, q = spec
    a, b, flags = alternatives(spec)
    h, x, y, obs = np.array(rows).transpose(1, 0, 2)
    x = x[:, p]
    v = None if not q else (y if law == 'range' else h)[:, q]
    def line(left, right):
        if law == 'direct':
            return left
        return np.abs(left-right) if law == 'range' else np.maximum(left, right)
    inc = np.log1p(24/np.asarray(LEVELS[law]))[obs]
    base = (line(x, v) == obs)*inc
    shift = []
    for i, j in ((a, b), (b, a)):
        left = x[:, np.where(flags & 1, j, i)]
        right = None if v is None else v[:, np.where(flags & 2, j, i)]
        delta = (line(left, right) == obs[:, i])*inc[:, i]-base[:, i]
        shift.append(delta.T)
    return base.sum(axis=1)-9*np.log(2.5), shift[0], shift[1]


def features(spec, rows, paid):
    yes, no, _ = decode(paid)
    other = [i for i in range(2, 48) if i not in yes and i not in no]
    z, d, e = effect(spec, rows)
    both = d+e
    def change(delta):
        return np.logaddexp(0., z+delta)-np.logaddexp(0., z)
    y = both[:, yes]
    unlabelled = change(both)[:, other]
    c = y.sum(axis=1)
    u = unlabelled.sum(axis=1)
    def support(single):
        return single[:, yes].sum(axis=1)+change(single)[:, other].sum(axis=1)
    left, right = support(d), support(e)
    total = c+u
    data = [c/10, u/10, np.minimum(left, right)/8, np.maximum(left, right)/8,
            (total-left-right)/4, np.abs(y).sum(axis=1)/16,
            np.abs(unlabelled).sum(axis=1)/16, np.maximum(y, 0).sum(axis=1)/8,
            (np.sign(d[:, 2:])*np.sign(e[:, 2:])).mean(axis=1),
            (y*y).sum(axis=1)/64, (unlabelled**2).sum(axis=1)/64,
            np.full(len(c), len(yes)/16), np.full(len(c), len(other)/32),
            np.full(len(c), np.mean(z[2:]>0))]
    return np.column_stack(data), total


def choose(logits):
    check(np.isfinite(logits).all() and len(logits) in (36, 108))
    used = set()
    edits = []
    for ix in np.argsort(-logits, kind='stable'):
        mass = int(np.floor(32/(1+np.exp(-np.clip(logits[ix], -60., 60.)))+.5))
        a, b, _ = MOVES[ix]
        if mass and a not in used and b not in used:
            edits.append((int(ix), mass))
            used.update((a, b))
    return edits


@lru_cache(256)
def joint_table(law, mass):
    """A site code contains B and the two local equality outcomes."""
    values = np.log1p(24/np.array(LEVELS[law]))
    base = [values[i % 4]*bool(i & 4) for i in range(16)]
    other = [values[i % 4]*bool(i & 8) for i in range(16)]
    share = mass/32
    return tuple(round(float(SCALE*np.log((1-share)*np.exp(base[i]+base[j])+
                       share*np.exp(other[i]+other[j])))) for i in range(16) for j in range(16))


def compile_edit(spec, edits):
    if not edits:
        return compile_match(spec)
    law, p, q = spec
    e = Emitter()
    h, x, y, obs = prepare(e, law == 'peak')
    zero = e.literal(0)
    score = zero
    limit = 0
    used = set()

    def same(site, left, right):
        val = x[p[left]]
        if law != 'direct':
            rhs = (y if law == 'range' else h)[q[right]]
            addr = e.add(e.node('affine', val, 4, 0), rhs)
            lut = tuple(abs(i-j) if law == 'range' else max(i, j)
                        for i in range(4) for j in range(4))
            val = e.gather(addr, lut)
        return e.eq(obs[site], val)

    for ix, mass in edits:
        check(type(ix) is int and 0 <= ix < (36 if law == 'direct' else 108))
        check(type(mass) is int and 1 <= mass <= 32)
        i, j, flags = MOVES[ix]
        check(i not in used and j not in used)
        used.update([i, j])
        def code(a, b):
            orig = e.choose(same(a, a, a), e.literal(4), zero)
            alt = same(a, b if flags & 1 else a, b if flags & 2 else a)
            return e.add(obs[a], e.add(orig, e.choose(alt, e.literal(8), zero)))
        idx = e.add(e.node('affine', code(i, j), 16, 0), code(j, i))
        weights = joint_table(law, mass)
        limit += max(weights)
        score = e.add(score, e.gather(idx, weights))
    weights = tuple(int(i) for i in np.rint(SCALE*np.log1p(24/np.array(LEVELS[law]))))
    for j in range(9):
        if j in used:
            continue
        limit += max(weights)
        score = e.add(score, e.choose(same(j, j, j), e.gather(obs[j], weights), zero))
    check(limit < 16384)
    return e.finish(e.gather(score, tuple(int(v >= CUT) for v in range(limit+1))))


def continuous(spec, edits, rows):
    z, d, e = effect(spec, rows)
    for ix, mass in edits:
        z += np.log(1+mass/32*np.expm1(d[ix]+e[ix]))
    return z
