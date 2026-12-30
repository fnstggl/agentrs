"""Cold completion of rank-preserving monotone functions on threshold sets."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from random import Random

import numpy as np


def _pairings(items):
    if not items:
        yield ()
        return
    a, *rest = items
    for b in rest:
        for p in _pairings([c for c in rest if c != b]):
            yield ((a, b),) + p


PAIRS = tuple(_pairings(range(8)))
MASKS = np.arange(256, dtype=np.uint8)
BITS = MASKS[:, None] >> np.arange(8, dtype=np.uint8) & 1
WIDTHS = BITS.sum(axis=-1, dtype=np.uint8)
RANKS = np.array([[s // (3**i) % 3 for i in range(4)] for s in range(81)], np.int8)
DIST = np.maximum(RANKS[:, None] - RANKS, 0).sum(axis=-1, dtype=np.uint8)
STATE = np.array([sum(3**i * (BITS[:, a] + BITS[:, b]) for i, (a, b) in enumerate(p))
                  for p in PAIRS], dtype=np.uint8)
# Nibbles of a wide integer hold exact independent counts from 0 through 8.
TARGET = sum(int(row.sum()) << (4*s) for s, row in enumerate(RANKS))


def _thresholds(waves):
    return np.packbits(np.asarray(waves)[..., None, :] >= np.arange(1, 8)[:, None],
                       axis=-1, bitorder='little')[..., 0]


def _pack(bits):
    return int.from_bytes(np.packbits(bits, bitorder='little'), 'little')


def _unpack(f):
    return np.unpackbits(np.frombuffer(f.to_bytes(11, 'little'), dtype=np.uint8),
                         count=81, bitorder='little')


@lru_cache(1)
def _dictionary():
    # All nonconstant monotone Boolean functions on <=4 of the 8 indicators.
    basis = np.array([c >= v for c in RANKS.T for v in (1, 2)], np.uint8)
    fns = [0, 1]
    for d in range(4):
        fns = [a | (b << (1 << d)) for a, b in product(fns, repeat=2) if a & ~b == 0]
    bit_lut = np.array(fns[1:-1])[:, None] >> np.arange(16) & 1
    dictionary = set()
    for idx in combinations(range(8), 4):
        v = np.array([1, 2, 4, 8]) @ basis[list(idx)]
        dictionary.update(map(_pack, bit_lut[:, v]))
    # A pair of ordered lanes just before the last decision must have
    # the same sum as two monotone functions of <=2 indicators. Keep
    # only this local truth-table relation. Never link up inner stages.
    small = set(map(_pack, basis))
    small.update(k for a, b in combinations(tuple(small), 2) for k in (a & b, a | b))
    mates = defaultdict(set)
    for x, y in combinations(sorted(small), 2):
        lo, hi = x & y, x | y
        mates[lo].add(hi)
        mates[hi].add(lo)
    funcs = sorted(dictionary, key=lambda f: (f not in mates, f))
    spread = [sum((f >> s & 1) << (4*s) for s in range(81)) for f in funcs]
    return funcs, spread, np.array(list(map(_unpack, funcs))), dict(mates)


def _configs(rows):
    prev, now, out = rows
    order = out[:, :, None] <= out[:, None, :]
    always = order.all(axis=0)
    repeated = order[(prev == now).all(axis=1)].all(axis=0)
    result = defaultdict(list)
    # If every wave repeats, delayed pairs are observationally identical
    # to ordinary ordering on the whole purchase history. Resolve this
    # ambiguity in favor of immediate behavior.
    only_repeats = np.array_equal(prev, now)
    for p in PAIRS:
        for lag in ([()] if only_repeats else [()] + list(combinations(p, 2))):
            variants = []
            for edge in p:
                valid = repeated if edge in lag else always
                variants.append([(a, b, edge in lag) for a, b in [edge, edge[::-1]]
                                 if valid[a, b]])
            result[lag].extend(product(*variants))
    return {k: v for k, v in result.items() if v}


def _screen(inputs, outputs, configs, stats):
    # Contracted one-sided distances on the observations. Sorting any delayed
    # outputs erases the hidden decision and restores monotonicity.
    unique = np.unique(np.stack((inputs.ravel(), outputs.ravel())), axis=1)
    x, y = unique
    in_states = STATE[:, x]
    bounds = DIST[in_states[:, :, None], in_states[:, None, :]]
    corrections = {}
    valid = defaultdict(list)
    for lag, settings in configs.items():
        z = y.copy()
        for a, b in lag:
            z ^= (BITS[z, a] > BITS[z, b]).astype(np.uint8)*((1 << a) + (1 << b))
        outdist = WIDTHS[z[:, None] & ~z]
        key = outdist.tobytes()
        if key not in corrections:
            corrections[key] = np.flatnonzero((bounds >= outdist).all(axis=(1, 2)))
        for p in corrections[key]:
            valid[int(p)].extend(settings)
    stats.update(configurations=sum(map(len, configs.values())),
                 inequalities=len(corrections)*len(PAIRS)*len(x)**2,
                 viable_configs=sum(map(len, valid.values())), viable_inputs=len(valid))
    return valid


def _pairer(p, thresholds, replies, stats):
    funcs, spread, bits, mates = _dictionary()
    prev, now, out = thresholds
    states = STATE[p, now]
    values = None
    cache = {}

    def candidates(a, b, lag):
        nonlocal values
        key = (a, b, lag)
        if key in cache:
            return cache[key]
        cache[key] = {}
        # The local sum is independent of the swap. Contradictory
        # observations of this function make the configuration impossible.
        counts = BITS[out, a] + BITS[out, b]
        seen = np.zeros((3, 81), np.uint8)
        seen[counts, states] = 1
        if seen.sum(axis=0).max() > 1:
            return {}
        z, one, two = map(_pack, seen)
        bins = defaultdict(list)
        stats['function_tests'] += len(funcs)
        for i, f in enumerate(funcs):
            if not f & z and f & two == two:
                bins[f & one].append(i)
        # Absence of a split is impossible on a permutation input.
        left, right = [], []
        for k, first in bins.items():
            if k > (k ^ one):
                continue
            second = bins.get(k ^ one, ())
            if len(left) + len(first)*len(second) > 32_768:
                stats['capped'] = True
                stats['skipped_pairs'] += 1
                return {}
            for i, j in product(first, second):
                if i != j:
                    left.append(i)
                    right.append(j)
        stats['candidate_pairs'] += len(left)
        if lag and left:
            if values is None:
                values = bits[:, STATE[p, np.stack([prev, now])]].sum(axis=-1, dtype=np.uint8)
            # Both orientations are needed. Strict comparison makes ties
            # informative, even when the previous wave was entirely zero.
            l, r = np.array(left+right), np.array(right+left)
            ok = (np.where(values[l, 0] > values[r, 0], values[r, 1], values[l, 1])
                  == replies[:, a]).all(axis=1)
            stats['lag_tests'] += len(ok)*len(replies)
            left, right = l[ok].tolist(), r[ok].tolist()
        ans = defaultdict(lambda: defaultdict(list))
        for i, j in zip(left, right):
            code = spread[i] + spread[j]
            f, g = funcs[i], funcs[j]
            pair = (f, g) if lag else (f & g, f | g)
            ans[code][pair].append((f, g))
        cache[key] = {k: [(f, g, choices) for (f, g), choices in m.items()] for k, m in ans.items()}
        return cache[key]
    return candidates


def _join(pairs, stats):
    ix = sorted(range(4), key=lambda i: len(pairs[i]))
    a, b, c, d = [pairs[i] for i in ix]
    n = len(a)*len(d)+len(b)*len(c)
    if stats['joins'] + n > 2_000_000 or len(a)*len(d) > 200_000:
        stats['capped'] = True
        stats['skipped_joins'] += 1
        return
    sums = defaultdict(list)
    for x in a:
        for y in d:
            sums[x+y].append((x, y))
    stats['joins'] += n
    for u in b:
        for v in c:
            for x, y in sums.get(TARGET-u-v, ()):
                combo = [None]*4
                for i, key in zip(ix, (x, u, v, y)):
                    combo[i] = pairs[i][key]
                yield from product(*combo)


def _cost(combo, stats):
    # A necessary local consistency condition. Each lane must have a
    # possible counterpart somewhere, with no global wiring assignment.
    mates = _dictionary()[3]
    score = 8
    for pairs in product(*(alternatives for _, _, alternatives in combo)):
        if stats['local_tests'] >= 500_000:
            stats['capped'] = True
            stats['local_cap'] = True
            return score
        stats['local_tests'] += 1
        lanes = {v for pair in pairs for v in pair}
        n = sum(not (f in mates and not mates[f].isdisjoint(lanes)) for f in lanes)
        if not n:
            return 0
        score = min(score, n)
    return score


def _complete(rows, stats):
    thresholds = _thresholds(rows)
    valid = _screen(thresholds[1], thresholds[2], _configs(rows), stats)
    found = {}
    for p, settings in valid.items():
        raw = _pairer(p, thresholds, rows[2], stats)
        enc = {}
        for edges in settings:
            pairs = []
            for edge in edges:
                options = raw(*edge)
                if not options:
                    break
                pairs.append(options)
            if len(pairs) != 4:
                continue
            for combo in _join(pairs, stats):
                lag, lanes = [], [None]*8
                stats['completions'] += 1
                for (a, b, delay), (f, g, _) in zip(edges, combo):
                    lanes[a], lanes[b] = f, g
                    if delay and f & ~g:
                        lag.append((a, b))
                k = tuple(lanes)
                if k not in enc:
                    local = np.array(list(map(_unpack, lanes)), np.uint8).T
                    enc[k] = np.packbits(local, axis=1, bitorder='little')[STATE[p]].tobytes()
                behavior = (enc[k], tuple(sorted(lag)))
                if found.get(behavior, 9):
                    found[behavior] = min(_cost(combo, stats), found.get(behavior, 9))
                if len(found) >= 4096 or stats['completions'] >= 100_000:
                    stats['capped'] = True
                    stats['model_cap'] = True
                    return found
    return found


@lru_cache(1)
def _design():
    rng = Random('threshold-completion/medoid')
    return _thresholds([[rng.sample(range(8), 8) if i < 128 else
                         [rng.randrange(8) for _ in range(8)] for i in range(192)]
                        for _ in range(2)])


def _medoid(found, stats):
    best = min((cost, len(lag)) for (_, lag), cost in found.items())
    models = sorted(k for k, c in found.items() if (c, len(k[1])) == best)
    stats.update(models=len(found), finalists=len(models), complexity=best[0])
    if len(models) == 1:
        return models[0]
    design = _design()
    stats['medoid_examples'] = len(models)*design.shape[1]
    enc = np.zeros((len(models), design.shape[1]), np.uint32)
    place = np.array([1 << (3*i) for i in range(8)], np.uint32)
    for m, (table, lag) in enumerate(models):
        before, current = BITS[np.frombuffer(table, dtype=np.uint8)[design]].sum(
            axis=-2, dtype=np.uint8)
        for a, b in lag:
            idx = before[:, a] > before[:, b]
            current[idx, a], current[idx, b] = current[idx, b], current[idx, a]
        enc[m] = current @ place
    votes = np.zeros(len(models), np.int64)
    for col in enc.T:
        _, idx, freq = np.unique(col, return_inverse=True, return_counts=True)
        votes += freq[idx]
    return models[int(votes.argmax())]


def _original():
    mat = BITS.copy()
    for i in range(0, 8, 2):
        mat[:, i] = BITS[:, i] & BITS[:, i+1]
        mat[:, i+1] = BITS[:, i] | BITS[:, i+1]
    return dict(table=np.packbits(mat, axis=1, bitorder='little').ravel().tolist(), lag=[])


def solve(rows):
    """Fit normalized (previous, current, output) triples. No polarity bit."""
    paid = np.asarray(rows)
    if (paid.ndim != 3 or paid.shape[1:] != (3, 8) or paid.dtype.kind not in 'iu'
            or not (1 <= len(paid) <= 32) or paid.min() < 0 or paid.max() > 7
            or not (np.sort(paid[:, 1]) == np.sort(paid[:, 2])).all()):
        raise ValueError('invalid paid data')
    stats = dict(rows=len(paid), function_tests=0, candidate_pairs=0, lag_tests=0,
                 joins=0, completions=0, local_tests=0, medoid_examples=0, capped=False,
                 original=False, empty=False, models=0, finalists=0,
                 configurations=0, inequalities=0, viable_configs=0, viable_inputs=0,
                 complexity=None, skipped_pairs=0, skipped_joins=0, local_cap=False,
                 model_cap=False, repeat_only=np.array_equal(paid[:, 0], paid[:, 1]))
    if np.all(np.sort(paid[:, 1].reshape(-1, 4, 2), axis=2).reshape(-1, 8) == paid[:, 2]):
        stats['original'] = True
        return _original(), stats
    found = _complete(paid.transpose(1, 0, 2), stats)
    if not found:
        stats['empty'] = True
        return _original(), stats
    table, lag = _medoid(found, stats)
    return dict(table=list(table), lag=list(map(list, lag))), stats


def predict(spec, waves):
    """Raw, head-free forecast. Only the last two waves matter."""
    masks = _thresholds(waves[-2:])
    before, current = BITS[np.asarray(spec['table'], np.uint8)[masks]].sum(
        axis=-2, dtype=np.uint8).tolist()
    for a, b in spec['lag']:
        if before[a] > before[b]:
            current[a], current[b] = current[b], current[a]
    return current


def build(spec):
    """Seven active lane sets share the same Boolean functions."""
    from bookflow.compile import Emitter
    e = Emitter()
    cmd = e.node('input')
    one, zero = e.literal(1), e.literal(0)
    save = e.eq(cmd, e.literal(64))
    masks = []
    for t in range(1, 8):
        delta = e.gather(cmd, [(1 << (x//8)) if x < 64 and x % 8 >= t else 0 for x in range(73)])
        cell = e.cell()
        old = e.read(cell)
        e.write(cell, e.choose(save, zero, e.add(old, delta)))
        masks.append(old)
    raw = []
    for i in range(8):
        lut = [(v >> i) & 1 for v in spec['table']]
        v = e.gather(masks[0], lut)
        for other in masks[1:]:
            v = e.add(v, e.gather(other, lut))
        raw.append(v)
    for a, b in spec['lag']:
        key = e.add(e.node('affine', raw[a], 8, 0), raw[b])
        signal = e.gather(key, [int(i//8 > i%8) for i in range(64)])
        swap = e.eq(e.latch(save, signal), one)
        raw[a], raw[b] = e.choose(swap, raw[b], raw[a]), e.choose(swap, raw[a], raw[b])
    out = raw[0]
    for i in range(1, 8):
        out = e.choose(e.eq(cmd, e.literal(65+i)), raw[i], out)
    return e.finish(out)
