"""Offline reconstruction of compiler bytes and synchronous integer evaluation."""
import base64
import json

import numpy as np

from material import key, payload, require


def soft_table(spec):
    require(set(spec) == {'field', 'scale'} and spec['scale'] == 240, 'field format')
    v = np.frombuffer(base64.b64decode(spec['field'], validate=True), np.uint8)
    require(v.size in (193, 193**2) and v.max() <= 240 and v[192::193].sum() == 0, 'field values')
    return v.reshape(-1, 193)


def soft_scores(spec, words):
    table = soft_table(spec)
    q = np.asarray(words)
    prev = np.zeros_like(q)
    if len(table) == 193:
        prev[:, 0] = 192
        prev[:, 1:] = q[:, :-1]
    return (table[prev, q].sum(1, dtype=np.int64)+120)//240


class Bytecode:
    def __init__(self):
        self.ops = []
        self.mem = []
        self.refs = {}
        self.token = self.put('input')

    def put(self, op, *args):
        node = (op, *args)
        if op == 'write' or node not in self.refs:
            self.refs[node] = len(self.ops)
            self.ops.append(node)
        return self.refs[node]

    def cell(self, init=0):
        self.mem.append(init)
        return len(self.mem)-1

    def get(self, index, table):
        return self.put('gather', index, tuple(table))

    def finish(self, node, round_count):
        slot = self.cell()
        out = self.put('combine', self.put('read', slot), node)
        self.put('write', slot, out)
        if round_count:
            out = self.get(out, ((v+120)//240 for v in range(15361)))
        sizes = [len(ins[2]) for ins in self.ops if ins[0] == 'gather']
        require(len(self.mem) <= 32 and len(self.ops) <= 256 and max(sizes) <= 16384
                and len(self.ops)+sum(sizes) <= 65536, 'program budget')
        return payload(dict(initial=self.mem, nodes=self.ops, out=out))

    def physical(self, rule):
        key(rule)
        op = self.put
        zero = op('constant', 0)
        col = self.get(self.token, (k//12 for k in range(193)))
        row = self.get(self.token, (k%12 for k in range(193)))
        def detect(values):
            center = self.get(col, [*values, 12])
            ix = op('combine', op('affine', center, 12, 0), row)
            return self.get(ix, (int(k < 144 and abs(k//12-k%12) <= 1) for k in range(156)))
        left = detect(rule[0])
        hit = op('select', op('compare', left, zero), detect(rule[1]), left)
        if rule[2]:
            slot = self.cell()
            step = op('select', op('compare', op('read', slot), zero), hit, zero)
            op('write', slot, hit)
        else:
            step = hit
        return self.finish(step, False)

    def field(self, spec):
        t = soft_table(spec)
        op = self.put
        if len(t) == 1:
            step = self.get(self.token, t[0].tolist())
        else:
            slot = self.cell(192)
            last = op('read', slot)
            op('write', slot, self.token)
            block = self.get(last, (j//65 for j in range(193)))
            offset = self.get(last, ((j%65)*193 for j in range(193)))
            index = op('combine', offset, self.token)
            values = t.ravel().tolist()+[0]*386
            step = self.get(index, values[:12545])
            for b in (1, 2):
                guard = op('compare', block, op('constant', b))
                step = op('select', guard, self.get(index, values[b*12545:(b+1)*12545]), step)
        return self.finish(step, True)


def build(spec):
    vm = Bytecode()
    return vm.field(spec) if type(spec) is dict else vm.physical(spec)


def evaluate(code, words):
    program = json.loads(code)
    ops = program['nodes']
    values = [None]*len(ops)
    state = [np.full(len(words), initial, dtype=np.int32) for initial in program['initial']]
    tables = {i: np.asarray(o[2], np.int32) for i, o in enumerate(ops) if o[0] == 'gather'}
    for tokens in np.asarray(words, np.int32).T:
        pending = state.copy()
        for k, instruction in enumerate(ops):
            op = instruction[0]
            if op == 'input':
                v = tokens
            elif op == 'read':
                v = state[instruction[1]]
            elif op == 'write':
                pending[instruction[1]] = values[instruction[2]]
                v = None
            elif op == 'affine':
                v = values[instruction[1]]*instruction[2]+instruction[3]
            elif op == 'constant':
                v = instruction[1]
            elif op == 'combine':
                v = values[instruction[1]]+values[instruction[2]]
            elif op == 'gather':
                v = tables[k][values[instruction[1]]]
            elif op == 'select':
                v = np.where(values[instruction[1]], values[instruction[2]], values[instruction[3]])
            elif op == 'compare':
                v = values[instruction[1]] == values[instruction[2]]
            else:
                raise ValueError('unexpected D01 instruction')
            values[k] = v
        state = pending
    result = values[program['out']]
    require(result.min() >= 0 and result.max() <= len(words[0]), 'terminal range')
    return result, len(ops), len(state)
