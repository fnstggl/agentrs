"""Offline D01 byte reconstruction, interpreter and exact comparison of endpoint laws."""
from functools import lru_cache
from hashlib import sha256
import json
from math import factorial
import numpy as np


OLD = [[[i, i+1, 0] for i in range(0, 8, 2)]]
V = np.arange(256)
BINARY = ((V[:, None] >> np.arange(8)) & 1).astype(np.uint8)
POWERS = (1 << np.arange(8)).astype(np.uint16)
CARD = BINARY.sum(1)
DENOMS = (factorial(8)**2, 8**16)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(x):
    return sha256(x if isinstance(x, bytes) else canonical(x)).hexdigest()


def validate(spec):
    if isinstance(spec, dict):
        check(set(spec) == {'table', 'lag'}, 'functional fields')
        lookup, lag = spec['table'], spec['lag']
        check(len(lookup) == 256 and all(type(q) is int and 0 <= q < 256 for q in lookup),
              'functional lookup range')
        check(np.array_equal(CARD, CARD[lookup]), 'nonconserving completion')
        t = np.asarray(lookup)
        check(all(not np.any(t & ~t[V | bit]) for bit in POWERS), 'nonmonotone completion')
        check(len(lag) <= 2 and all(len(pair) == 2 for pair in lag), 'lag shape')
        used = [u for pair in lag for u in pair]
        check(all(type(u) is int and 0 <= u < 8 for u in used)
              and len(set(used)) == len(used), 'lag roles')
        return
    check(type(spec) is list and len(spec) in (1, 4), 'graph depth')
    for k, stage in enumerate(spec):
        check(type(stage) is list and len(stage) == 4, 'stage')
        lanes = []
        for i, j, d in stage:
            check(type(i) is type(j) is type(d) is int and d in (0, 1), 'edge syntax')
            lanes += [i, j]
        check(sorted(lanes) == list(range(8)), 'edge overlap')
        count = sum(e[2] for e in stage)
        check(count == 0 or (count == 2 and k == len(spec)-1), 'illegal memory')


def words(waves):
    return [u for k, row in enumerate(waves) for u in
            ([64] if k else []) + [8*j+q for j, q in enumerate(row)]] + list(range(65, 73))


def predict(spec, queries):
    x = np.asarray(queries, np.int16)[:, -2:, :].copy()
    if isinstance(spec, dict):
        cuts = x[:, :, None, :] > np.arange(7)[:, None]
        addresses = cuts @ POWERS
        x = BINARY[np.asarray(spec['table'])[addresses]].sum(2)
        delayed = spec['lag']
    else:
        delayed = []
        for stage in spec:
            for i, j, d in stage:
                if d:
                    delayed.append((i, j))
                else:
                    x[:, :, [i, j]] = np.sort(x[:, :, [i, j]], axis=2)
    prior, current = x[:, 0], x[:, 1]
    for i, j in delayed:
        select = prior[:, i] > prior[:, j]
        current[select, i], current[select, j] = current[select, j], current[select, i]
    return current.astype(np.uint8)


class Builder:
    def __init__(self):
        self.ops = []
        self.index = {}
        self.initial = []

    def put(self, op, *args):
        key = (op, *args)
        if op != 'write' and key in self.index:
            return self.index[key]
        idx = len(self.ops)
        self.index[key] = idx
        self.ops.append(key)
        return idx

    def store(self):
        i = len(self.initial)
        self.initial.append(0)
        return i, self.put('read', i)

    def complete(self, answer):
        obj = dict(initial=self.initial, nodes=self.ops, out=answer)
        check(len(self.initial) <= 32 and len(self.ops) <= 256, 'D01 program size')
        sizes = [len(args[1]) for op, *args in self.ops if op == 'gather']
        check(max(sizes) <= 16384 and len(self.ops)+sum(sizes) <= 65536, 'D01 table size')
        return obj


def assemble(spec, sentinel=False):
    validate(spec)
    vm = Builder()
    op = vm.put
    cmd = op('input')
    const = lambda value: op('constant', value)
    match = lambda a, b: op('compare', a, b)
    at = lambda a, values: op('gather', a, tuple(values))
    add = lambda a, b: op('combine', a, b)
    mux = lambda flag, a, b: op('select', flag, a, b)
    def condition(a, b):
        index = add(op('affine', a, 8, 0), b)
        return at(index, (int(i > j) for i in range(8) for j in range(8)))
    def previous(signal):
        slot, old = vm.store()
        op('write', slot, mux(clock, signal, old))
        return old
    if isinstance(spec, dict):
        one, zero = const(1), const(0)
        clock = match(cmd, const(64))
        cuts = []
        for k in range(7):
            lut = [1 << (j//8) if j%8 > k else 0 for j in range(64)] + [0]*9
            delta = at(cmd, lut)
            slot, old = vm.store()
            op('write', slot, mux(clock, zero, add(old, delta)))
            cuts.append(old)
        outputs = []
        for i in range(8):
            lut = [(q >> i) & 1 for q in spec['table']]
            total = at(cuts[0], lut)
            for lane in cuts[1:]:
                total = add(total, at(lane, lut))
            outputs.append(total)
        for i, j in spec['lag']:
            a, b = outputs[i], outputs[j]
            flag = match(previous(condition(a, b)), one)
            outputs[i], outputs[j] = mux(flag, b, a), mux(flag, a, b)
    else:
        val = at(cmd, (j & 7 for j in range(73)))
        one = const(1)
        clock = match(cmd, const(64))
        outputs = []
        for i in range(8):
            flag = at(cmd, (int(j//8 == i) for j in range(73)))
            slot, old = vm.store()
            op('write', slot, mux(match(flag, one), val, old))
            outputs.append(old)
        for stage in spec:
            for i, j, lag in stage:
                a, b = outputs[i], outputs[j]
                test = condition(a, b)
                flag = match(one, previous(test) if lag else test)
                outputs[i], outputs[j] = mux(flag, b, a), mux(flag, a, b)
    result = outputs[0]
    for i, value in enumerate(outputs[1:], start=66):
        result = mux(match(cmd, const(i)), value, result)
    if sentinel:
        s = len(vm.ops)
        vm.ops.extend([('input',), ('constant', 65), ('compare', s, s+1),
                       ('gather', result, tuple(range(1, 8))+(0,)), ('select', s+2, s+3, result)])
        result = s+4
    return vm.complete(result)


def execute(code, tokens):
    """Interpret the reconstructed bytes on a batch, with simultaneous memory writes."""
    spec = json.loads(code)
    ops = spec['nodes']
    scratch = [None]*len(ops)
    tables = {i: np.array(op[2], np.int32) for i, op in enumerate(ops) if op[0] == 'gather'}
    state = [np.full(len(tokens), t, np.int32) for t in spec['initial']]
    outputs = []
    for column in np.asarray(tokens, np.int32).T:
        after = state.copy()
        for k, ins in enumerate(ops):
            name = ins[0]
            if name == 'gather':
                value = tables[k][scratch[ins[1]]]
            elif name == 'select':
                value = np.where(scratch[ins[1]], scratch[ins[2]], scratch[ins[3]])
            elif name == 'combine':
                value = scratch[ins[1]]+scratch[ins[2]]
            elif name == 'input':
                value = column
            elif name == 'constant':
                value = ins[1]
            elif name == 'compare':
                value = scratch[ins[1]] == scratch[ins[2]]
            elif name == 'read':
                value = state[ins[1]]
            elif name == 'write':
                after[ins[1]] = scratch[ins[2]]
                value = None
            elif name == 'affine':
                value = scratch[ins[1]]*ins[2]+ins[3]
            else:
                raise ValueError('unsupported bytecode')
            scratch[k] = value
        outputs.append(scratch[spec['out']])
        state = after
    result = np.asarray(outputs[-8:]).T
    check(result.min() >= 0 and result.max() < 8, 'D01 output range')
    return result.astype(np.uint8)


def key(spec):
    base = predict(spec, np.stack((np.zeros_like(BINARY), BINARY), axis=1))
    lag = spec['lag'] if isinstance(spec, dict) else [(i, j) for i, j, d in spec[-1] if d]
    return (base @ POWERS).astype(np.uint8).tobytes(), tuple(map(tuple, lag))


@lru_cache(maxsize=2)
def transitions(ties):
    pair = (V[:, None] & V) == V[:, None]
    if not ties:
        pair &= CARD[:, None]+1 == CARD
    return np.where(pair)


def wave_counts(attributes, acceptable, ties):
    """Sum chain paths directly on the graph of nested masks and switch flags."""
    src, dst = transitions(ties)
    k = len(acceptable)
    weights = np.zeros((k, 256), np.int64)
    weights[0, 0] = 1
    if k > 1:
        to = 256*(np.arange(k)[:, None] | attributes[dst])+dst
        # Exact integer accumulations, each bounded by 8**8.
        for _ in range(7):
            count = np.bincount(to.ravel(), weights=weights[:, src].ravel(), minlength=256*k)
            weights = count.astype(np.int64).reshape(k, 256)
        before = weights.sum(1)
    else:
        before = np.array([8**8 if ties else factorial(8)])
    weights.fill(0)
    weights[:, 0] = 1
    for _ in range(7):
        # Count paths preserving agreement at each cut, separately for each prior state.
        to = 256*np.arange(k)[:, None]+dst
        count = np.bincount(to.ravel(), weights=weights[:, src].ravel(), minlength=256*k)
        weights = count.astype(np.int64).reshape(k, 256)*acceptable
    return before, weights.sum(1)


@lru_cache(maxsize=None)
def disagreement(left, right):
    local = []
    events = np.zeros(256, np.uint8)
    bit = 1
    for raw, lag in (left, right):
        table = BINARY[np.frombuffer(raw, dtype=np.uint8)]
        swaps = []
        for i, j in lag:
            mask = table[:, i] > table[:, j]
            if mask.any():
                events[mask] |= bit
                swaps.append((i, j, bit))
                bit *= 2
        local.append((table, swaps))
    maps = []
    for table, swaps in local:
        states = np.broadcast_to(table, (bit, 256, 8)).copy()
        for i, j, flag in swaps:
            selected = (np.arange(bit) & flag) != 0
            states[selected, :, i], states[selected, :, j] = states[selected, :, j], states[selected, :, i]
        maps.append(states @ POWERS)
    good = maps[0] == maps[1]
    out = []
    for ties, den in enumerate(DENOMS):
        before, after = wave_counts(events, good, bool(ties))
        check(int(before.sum())**2 == den and np.max(after)**2 <= den, 'chain denominator')
        out.append([den-int(before@after), den])
    return out
