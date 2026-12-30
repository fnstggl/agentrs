"""Exact fresh-input accuracy from compiled D01 integer score components."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
import numpy as np

from lab.exchange import compile_edit
from lab.graph import Program

KINDS = ('keep', 'invert', 'direct', 'range', 'peak')
ARMS = ('privileged', 'em', 'fixed', 'initial', 'after100', 'after1000', 'single', 'shuffled', 'live')
MAX_COMPONENT = 4
CHUNK = 1 << 17
DECODERS = {tuple(i//d % 4 for i in range(64)): f for d, f in zip((1, 4, 16), ('X', 'Y', 'B'))}


def require(test, why):
    if not test:
        raise ValueError(why)


def digest(obj):
    if not isinstance(obj, bytes):
        obj = json.dumps(obj, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    return sha256(obj).hexdigest()


def truth(g, k):
    draw = Random(2606140+g)
    p, q = [draw.sample(range(9), 9) for _ in range(2)]
    if k in KINDS[:2]:
        return ['direct', list(range(9)), []], int(k == 'invert')
    return [k, p, q if k != 'direct' else []], draw.randrange(2)


def expression(vm):
    """Substitute input symbols, propagating pre-step state through the public 18-cell sequence."""
    state = vm.initial
    for step in range(18):
        @lru_cache(None)
        def read(i):
            op, *args = vm.ops[i]
            if op == 'constant':
                return args[0]
            if op == 'read':
                return state[args[0]]
            if op == 'input':
                return ('H', step) if step < 9 else ('packed', step-9)
            v = read(args[0])
            if op == 'compare' and isinstance(v, int) and isinstance(read(args[1]), int):
                return v == read(args[1])
            if op == 'select' and type(v) is bool:
                return read(args[1 if v else 2])
            if op == 'gather':
                table = args[1]
                if type(v) is int:
                    require(0 <= v < len(table), 'constant gather')
                    return table[v]
                if v[0] == 'packed':
                    return (DECODERS[table], v[1])
                return op, table, v
            if op == 'affine':
                return op, tuple(args[1:]), v
            require(op in ('combine', 'compare', 'select'), 'unknown score operation')
            return op, (), v, *(read(j) for j in args[1:])
        if step == 17:
            return read(vm.out)
        later = list(state)
        for op, *args in vm.ops:
            if op == 'write':
                later[args[0]] = read(args[1])
        state = tuple(later)


def split(expr, world):
    """Group additive terms by connected source dependencies in true channel coordinates."""
    law, p, q = world
    require(expr[0] == 'gather', 'output format')
    threshold = expr[1].index(1)
    require(all(v == int(i >= threshold) for i, v in enumerate(expr[1])), 'threshold')
    def terms(node):
        if node == 0:
            return
        if node[0] == 'combine':
            for arg in node[2:]:
                yield from terms(arg)
        else:
            yield node
    def coordinates(node):
        if type(node) is int:
            return node
        op, n, *children = node
        if op == 'B':
            return 'v', n, 2
        if op == 'X':
            return 'v', p.index(n), 0
        if op in ('Y', 'H'):
            require((op, law) in (('Y', 'range'), ('H', 'peak')), 'wrong field')
            return 'v', q.index(n), 1
        require(children, 'unconsumed input')
        return op, n, *(coordinates(a) for a in children)
    def sources(node):
        if type(node) is int:
            return set()
        return {node[1]} if node[0] == 'v' else set().union(*(sources(a) for a in node[2:]))
    def local(node, ids):
        if type(node) is int:
            return node
        if node[0] == 'v':
            return 'v', ids.index(node[1]), node[2]
        return node[0], node[1], *(local(y, ids) for y in node[2:])
    blocks = []
    for node in map(coordinates, terms(expr[2])):
        group, body = sources(node), [node]
        for key, old in blocks.copy():
            if group & key:
                blocks.remove((key, old))
                group.update(key)
                body.extend(old)
        blocks.append((group, body))
    require(sum(len(key) for key, _ in blocks) == 9, 'missing channel')
    return threshold, len(expr[1]), tuple((len(key), tuple(local(node, sorted(key)) for node in body))
                                          for key, body in blocks)


def score(node, values):
    if type(node) is int:
        return node
    op, arg, *children = node
    if op == 'v':
        return values[arg][children[0]]
    x, *others = [score(a, values) for a in children]
    if op == 'gather':
        require(np.min(x) >= 0 and np.max(x) < len(arg), 'table bounds')
        return np.asarray(arg, dtype=np.int64)[x]
    if op == 'select':
        return np.where(x, *others)
    if op == 'compare':
        return x == others[0]
    require(op in ('combine', 'affine'), 'unknown primitive')
    y = x + others[0] if op == 'combine' else x*arg[0] + arg[1]
    require(np.min(y) >= -2**31 and np.max(y) < 2**31, 'int32')
    return y


def mechanism(law, x, v):
    if law == 'direct':
        return x
    return abs(x-v) if law == 'range' else np.maximum(x, v)


@lru_cache(None)
def distribution(law, k, body):
    require(1 <= k <= MAX_COMPONENT, 'enumeration cap')
    hist = Counter(), Counter()
    freq = Counter(int(mechanism(law, x, v)) for x, v in product(range(4), repeat=2))
    for start in range(0, 64**k, CHUNK):
        index = np.arange(start, min(start+CHUNK, 64**k), dtype=np.int64)
        values = [[(index >> (6*j+2*f)) & 3 for f in range(3)] for j in range(k)]
        weight = np.ones((2, len(index)), dtype=np.int64)
        for x, v, b in values:
            n = np.asarray([freq[i] for i in range(4)])[b]
            weight[0] *= n
            weight[1] *= n+24*(b == mechanism(law, x, v))
        gains = sum(score(node, values) for node in body)
        require(0 <= gains.min() <= gains.max() < 16384, 'partial score')
        for counter, w in zip(hist, weight):
            # All nonnegative partial sums are integers <= 640^4 < 2^53.
            bins = np.bincount(gains, w)
            counter.update({int(i): int(bins[i]) for i in np.flatnonzero(bins)})
    for h, d in zip(hist, (256, 640)):
        require(sum(h.values()) == d**k, 'component normalization')
    return hist


def combine(items, cutoff):
    """Saturate only nonnegative partial sums at the final decision boundary."""
    acc = {0: 1}
    for block in sorted(items, key=len):
        out = defaultdict(int)
        for a, x in acc.items():
            for b, y in block.items():
                out[min(a+b, cutoff)] += x*y
        acc = out
    return acc.get(cutoff, 0), sum(acc.values())


@lru_cache(None)
def rate(law, threshold, width, pieces):
    parts = [distribution(law, k, body) for k, body in pieces]
    require(sum(max(h) for _, h in parts) < width, 'output gather range')
    correct = Fraction()
    for bit, size in enumerate((256, 640)):
        positive, total = combine([part[bit] for part in parts], threshold)
        require(total == size**9, 'joint normalization')
        correct += Fraction(positive if bit else total-positive, 2*total)
    return correct


def measure(raw, world):
    vm = Program.load(raw)
    require(vm.dump() == raw, 'roundtrip')
    cut, width, parts = split(expression(vm), world)
    largest = max(k for k, _ in parts)
    if largest > MAX_COMPONENT:
        return None, largest
    return rate(world[0], cut, width, tuple(sorted(parts, key=repr))), largest


def deployment(lock, arm, world):
    """Rebuild graphs from their chosen assignments and edits, never from fresh answers."""
    record = lock['arms'].get(arm)
    spec = world if arm == 'privileged' else lock['pivot']
    chosen = record['choices'] if record else []
    vm = compile_edit(spec, chosen)
    raw = vm.dump()
    key = digest(raw.encode())
    if record is not None:
        count = 36 if spec[0] == 'direct' else 108
        require(key == record['raw'] and (chosen or key == lock['original']), 'edit identity')
        require(len(raw.encode()) == record['bytes'] and len(vm.ops) == record['nodes'], 'program size')
        require(sum(len(a[1]) for op, *a in vm.ops if op == 'gather') == record['literals'], 'tables')
        require(count == record['eligible'] == len(record['score']) and
                record['rejected'] == count-len(chosen), 'eligibility')
    if arm == 'em':
        require(key == lock['original'], 'point identity')
    exact, largest = measure(raw, world)
    return exact, largest, key, len(chosen)


def compare(series, reference):
    return [sum(1 for a, b in zip(series, reference) if (a > b)-(a < b) == sign)
            for sign in (1, 0, -1)]


def inspect(folder):
    source = (folder/'edits'/'key').read_bytes()
    key = json.loads(source)
    require(key['data'] == digest((folder/'base'/'active.key').read_bytes()), 'upstream source')
    require(all(digest(Path(name).read_bytes()) == tag for name, tag in key['code'].items()), 'code lock')
    expected = {f'{g}-{k}.json' for g in range(16) for k in KINDS}
    require(expected == {f.name for f in (folder/'edits').glob('*.json')}, 'coverage')
    records, commitments, caps, sizes = {}, {}, [], Counter()
    edits = Counter()
    for g, k in product(range(16), KINDS):
        world, flip = truth(g, k)
        name = f'{g}-{k}'
        base = json.loads((folder/'base'/(name+'-active.json')).read_bytes())[0]
        locks = json.loads((folder/'edits'/(name+'.json')).read_bytes())[0]
        require(locks.keys() == {'16', '32'}, 'budget')
        for n, lock in locks.items():
            prefix = base['paid'][:int(n)]
            require(prefix[:2] == [[0, 1-flip], [1, flip]] and digest(prefix) == lock['paid'], 'head')
            old = base['locks'][n]['graphs']['em']
            require(lock['pivot'] == old['spec'] and lock['original'] == old['key'], 'wrong pivot')
            require(lock['arms'].keys() == set(ARMS[2:]), 'arm set')
            rates, hashes = [], []
            for arm in ARMS:
                if arm in lock['arms']:
                    grades = lock['arms'][arm]['scores']
                    require(grades.keys() == ({'16', '32'} if n == '16' else {'32'}), 'grade caps')
                    require(grades[n] == grades['32'], 'frozen grade')
                value, largest, tag, count = deployment(lock, arm, world)
                sizes[largest] += 1
                if value is None:
                    caps.append([name, n, arm, largest])
                elif rates and rates[0] is not None:
                    require(value <= rates[0], 'privileged dominance')
                edits[k, n, arm] += int(count > 0)
                hashes.append(tag)
                rates.append(value)
            commitments[name+'-'+n] = [lock['paid'], *hashes]
            records[g, k, n] = rates
    # Common denominator for integer joint counts and two event classes.
    denom = 2*1280**9
    pool = sorted({u for rates in records.values() for u in rates if u is not None})
    require(all(denom % u.denominator == 0 for u in pool), 'denominator')
    ids = {u: i for i, u in enumerate(pool)}
    by_unit = {f'{g}-{k}-{n}': [ids.get(x) for x in rates] for (g, k, n), rates in records.items()}
    summary = {}
    for k, n in product(KINDS, ('16', '32')):
        vectors = list(zip(*(records[g, k, n] for g in range(16))))
        rows = {}
        for arm, values in zip(ARMS, vectors):
            mean = None if None in values else float(sum(values)/16)
            diff = [None if None in values or None in ref else compare(values, ref)
                    for ref in vectors[1:3]]
            rows[arm] = [mean, edits[k, n, arm], *diff]
        summary[k+'-'+n] = rows
    return dict(source=digest(source), graph_commitments=digest(commitments), arms=ARMS,
                largest_component=sizes, enumeration_limit=MAX_COMPONENT, capped=caps,
                layouts={'16': ['16-16', '16-32'], '32': ['32-32']},
                denominator=str(denom), numerators=[str(int(u*denom)) for u in pool], index=by_unit,
                columns=['mean', 'any_edit', 'win_tie_loss_em', 'win_tie_loss_fixed'], summary=summary)


if __name__ == '__main__':
    print(json.dumps(inspect(Path(sys.argv[1])), sort_keys=True, separators=(',', ':')))
