"""Exact independent distances through branching on interval boundaries."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

OPS = dict(add=np.add, sub=np.subtract, min=np.minimum, max=np.maximum)
WIRES = list(product(range(-1, 2), range(-1, 3)))
SOURCES = ('intervals/distance.py', 'intervals/distance.md', 'intervals/distance.cpp',
           'lab/paired_edits.py', 'lab/interval_fit.py', 'intervals/choices.json',
           'intervals/archive.json')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return sha256(data if type(data) is bytes else
                  json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def grammar():
    trees = list(range(6))
    terms = []
    for a, b in ((range(6), range(6)), (range(6), range(6, 105)), (range(6, 105), range(6))):
        for i, j, op in product(a, b, OPS):
            if i <= j or op == 'sub':
                trees.append([op, trees[i], trees[j]])
                terms.append((i, j, OPS[op]))
    check(len(trees) == 3075, 'inventory')
    return trees, terms


TREES, TERMS = grammar()


def values(x):
    v = np.empty((len(TREES), x.size//6), dtype=np.int16)
    v[:6] = x.reshape(-1, 6).T
    for t, (i, j, op) in enumerate(TERMS, 6):
        op(v[i], v[j], out=v[t])
    return v


def signals(v):
    # First expression with each complete signal determines the public class index.
    codes = {}
    index = [codes.setdefault(row.tobytes(), len(codes)) for row in v]
    bank = np.frombuffer(b''.join(codes), dtype=v.dtype).reshape(len(codes), -1)
    return index, bank


def replay(values, program):
    if type(program) is int:
        return values[program].reshape(-1, 8)
    g, p, h, q, r, s = program
    check((r, s) in WIRES and all(0 <= i < len(values) for i in program[:4]), 'program')
    u = v = 0
    out = []
    for row in values[[g, p, h, q]].reshape(4, -1, 8).transpose(2, 0, 1):
        gate, left, other, right = row
        past = (u, v, 0)
        a = np.where(gate > past[r], left, left+u)
        b = np.where(other > (u, v, a, 0)[s], right, right+v)
        out.append(a-b)
        u, v = a, b
    return np.stack(out, axis=1)


def fitted(v, program, y):
    raw = replay(v, program)
    error = [int(abs(raw*s-y).sum()) for s in (1, -1)]
    return min(error), 1 if error[0] <= error[1] else -1


def bits(x):
    return int.from_bytes(np.packbits(x, bitorder='little').tobytes(), 'little')


def payloads(v, y):
    # Intersect Q using every reset for each fixed P.
    resets = v[:, ::8].T
    eq = [{int(a): bits(col == a) for a in np.unique(col)} for col in resets]
    full = (1 << len(v))-1
    target = y[::8]
    for s in (1, -1):
        for i, row in enumerate(resets.T.tolist()):
            candidates = full
            for mask, a, d in zip(eq, row, target, strict=True):
                candidates &= mask.get(a-s*d, 0)
                if not candidates:
                    break
            while candidates:
                bit = candidates & -candidates
                yield i, bit.bit_length()-1, s
                candidates ^= bit


def masks(v):
    cuts = np.arange(-10, 10)
    packed = np.packbits(v.T[:, None, :] > cuts[None, :, None], axis=-1, bitorder='little')
    return [[int.from_bytes(w, 'little') for w in tick] for tick in packed]


def restrict(tick, threshold, reset):
    mask = tick[min(19, max(0, threshold+10))]
    return mask if reset else ~mask


def rectangles(p, q, target, wire, cuts, all_bits):
    # State triples are (A, feasible G mask, feasible H mask). A minus B is observed.
    r, s = wire
    states = [(0, all_bits, all_bits)]
    for t, (left, right, d) in enumerate(zip(p, q, target, strict=True)):
        if t % 8 == 0:
            states = [(0, gs, hs) for _, gs, hs in states]
        old = target[t-1] if t % 8 else 0
        following = []
        for a, gs, hs in states:
            b = a-old
            # Enumerate both boundary decisions. Merge identical futures for
            # a zero old total without constraining its trigger.
            for carry_a in ((0, a) if a else (0,)):
                u = left+carry_a
                carry_b = u-right-d
                if carry_b not in (0, b):
                    continue
                g = gs if not a else gs & restrict(cuts[t], (a, b, 0)[r], carry_a == 0)
                h = hs if not b else hs & restrict(cuts[t], (a, b, u, 0)[s], carry_b == 0)
                if g and h:
                    following.append((u, g, h))
        if not following:
            return
        states = following
    for _, gs, hs in states:
        yield gs, hs


def solve(v, y, parent, shortlist=None):
    target = y.ravel().tolist()
    all_bits = (1 << len(v))-1
    cuts = masks(v)
    origin_g, origin_h = 1 << parent[0], 1 << parent[2]
    result = [None]*12
    pairs = list(payloads(v, target))
    products, covered = 0, False
    if shortlist is not None:
        sets = [sum(1 << k for k in sub) for sub in shortlist]
        same = WIRES.index(tuple(parent[4:]))
    for i, j, sign in pairs:
        payload_cost = int(i != parent[1])+int(j != parent[3])
        p, q = v[i].tolist(), v[j].tolist()
        required = [sign*d for d in target]
        for k, wire in enumerate(WIRES):
            for a, b in rectangles(p, q, required, wire, cuts, all_bits):
                products += 1
                edits = payload_cost+int(not (a & origin_g))+int(not (b & origin_h))
                if result[k] is None or edits < result[k]:
                    result[k] = edits
                if shortlist is not None and k == same and edits <= 2:
                    if edits <= 1:
                        covered = True
                    elif ((i == parent[1] or i in shortlist[1]) and
                          (j == parent[3] or j in shortlist[3]) and
                          a & (origin_g | sets[0]) and b & (origin_h | sets[2])):
                        covered = True
    pairs.sort(key=lambda x: int(x[0] != parent[1])+int(x[1] != parent[3]))
    return result, pairs, products, covered

def validate(answers, expected, v, y, ids, parent):
    check(len(answers) == len(expected) == 12, 'wiring count')
    verified = 0
    for wire, out, cost in zip(WIRES, answers, expected, strict=True):
        if out is None:
            check(cost is None, 'false infeasibility')
            continue
        edit = out['edit']
        check(len(edit) == 6 and tuple(edit[-2:]) == wire, 'mismatched wiring')
        changed = sum(ids[edit[j]] != ids[parent[j]] for j in range(4))
        check(changed == out['cost'] == cost and
              sum(edit[j] != parent[j] for j in range(4)) == changed, 'witness cost')
        check(fitted(v, edit, y) == (0, out['sign']), 'witness execution')
        verified += 1
    return verified


def read(path):
    return json.loads(path.read_bytes())[0]


def profile(v, y, ids, bank, parent, witness):
    # Count minimum signal-level solutions at this wiring and locate the
    # supplied answer among distinct single-replacement alternatives.
    wire = tuple(parent[4:])
    g, p, h, q = [ids[i] for i in parent[:4]]
    required = y.ravel().tolist()
    cuts = masks(bank)
    count = 0
    for i, j, sign in payloads(bank, required):
        for a, b in rectangles(bank[i].tolist(), bank[j].tolist(), [sign*z for z in required],
                               wire, cuts, (1 << len(bank))-1):
            edits = int(i != p)+int(j != q)+int(not a & (1 << g))+int(not b & (1 << h))
            if edits == 2:
                count += (1 if a & (1 << g) else a.bit_count())*(1 if b & (1 << h) else b.bit_count())
    by_site = {}
    for site, new in enumerate(witness['edit'][:4]):
        if new == parent[site]:
            continue
        choices = []
        for alt in range(len(v)):
            trial = parent.copy()
            trial[site] = alt
            choices.append(fitted(v, trial, y))
        rank = {ids[parent[site]]: 0}
        for j in sorted(range(len(v)), key=lambda j: choices[j][0]):
            rank.setdefault(ids[j], len(rank))
        by_site['GPHQ'[site]] = dict(cost_sign=choices[new], rank=rank[ids[new]], alternatives=len(rank)-1)
    return dict(original=parent, cost_sign=fitted(v, parent, y), witness=witness, sites=by_site,
                signed_signal_solutions=count)


def inspect(tape, plan, n, saved, summary, misses, label):
    x, y = tape['x'][:n], tape['y'][:n]
    tree = plan['parent']['tree']
    check(plan['prefix'] == sha([x, y]), 'prefix')
    y = np.array(y)
    summary['rows'] += 1
    if type(tree) is int:
        check(0 <= tree < 6 and plan['loss'] == 0 and saved == {'exact': True}, 'raw')
        col = np.array(x)[:, :, tree]
        check(np.array_equal(col, y) or np.array_equal(-col, y), 'raw answers')
        summary['raw'] += 1
        return None

    v = values(np.array(x))
    ids, bank = signals(v)
    original = [TREES.index(expr) for expr in tree[:4]]+tree[4:]
    parent = [ids[t] for t in original[:4]]+original[4:]
    at = WIRES.index(tuple(original[-2:]))
    loss, _ = fitted(v, original, y)
    check(loss == plan['loss'], 'parent cost')
    if not loss:
        check(saved == {'exact': True}, 'exact status')
        summary['exact'] += 1
        sets = None
    else:
        check(original == plan['record']['p'] and saved['original'] == at, 'parent')
        sets = [{ids[t] for t in line} for line in plan['record']['ids']]
        check(len(sets) == 4 and all(len(z) == 16 and parent[j] not in z
                                     for j, z in enumerate(sets)), 'shortlists')
    best, pairs, products, covered = solve(bank, y, parent, sets)
    summary.update(first_pairs=len(pairs), rectangles=products, wire_minima=12)
    if loss:
        check(len(bank) == saved['width'] and len(pairs) == saved['pairs'] and
              sha(np.array(pairs, dtype='<i4').tobytes()) == saved['attempts'], 'first pairs')
        skipped, attempted, ticks, words, completed = saved['work']
        check(skipped+attempted == len(bank)*len(pairs)*12 and
              attempted <= ticks <= attempted*y.size and 0 <= completed <= attempted and
              0 <= words <= ticks*((len(bank)+63)//64), 'work bounds')
        summary['witnesses'] += validate(saved['witness'], best, v, y, ids, original)
        summary['certified_missing'] += best.count(None)
        check((plan['actions']['single']['paid'] == 0) == (best[at] == 1), 'single coverage')
        check((plan['actions']['full']['paid'] == 0) == covered, 'joint coverage')
        if covered:
            summary['covered'] += 1
        elif best[at] == 2:
            summary['shortlist_miss'] += 1
            misses[label] = profile(v, y, ids, bank, original, saved['witness'][at])
        elif min(t for t in best if t is not None) <= 2:
            summary['wire_miss'] += 1
        else:
            summary['larger'] += 1
    else:
        check(best[at] == 0, 'zero distance')
    summary['original_'+str(best[at])] += 1
    summary['free_'+str(min(t for t in best if t is not None))] += 1
    return [at, best]


def verify(public, root):
    fingerprint = json.loads((root/'key').read_bytes())
    check(fingerprint == {p: sha(Path(p).read_bytes()) for p in SOURCES}, 'source digests')
    rows, misses = {}, {}
    summary = Counter({name: 0 for name in ('covered', 'shortlist_miss', 'wire_miss', 'larger')})
    for buyer in ('active', 'fixed', 'dense'):
        for g in range(16):
            data = read(root/f'{buyer}-{g}.json')
            check(set(data) == {'keep', 'invert', 'route', 'cascade', 'feedback'}, 'kinds')
            for kind, prefix in data.items():
                name = f'{g}-{kind}.json'
                tape = read(public/'fit'/buyer/name)['tape']
                locks = read(public/'paired/pick'/buyer/name)
                check(set(prefix) == set(locks) == {'16', '32'}, 'budgets')
                for n, saved in prefix.items():
                    label = f'{buyer}/{g}/{kind}/{n}'
                    entry = inspect(tape, locks[n], int(n), saved, summary, misses, label)
                    if entry is not None:
                        rows[label] = entry
    return dict(source=sha(fingerprint), summary=summary, structural=rows, missed_pairs=misses)


if __name__ == '__main__':
    print(json.dumps(verify(*map(Path, sys.argv[1:])), sort_keys=True, separators=(',', ':')))
