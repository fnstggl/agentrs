"""Scoped document adapter. Supplied item/stack semantics, synthesized read-once predicates.
An expression is a leaf index or an (operator, left, right) tuple.
"""
from functools import lru_cache
from .graph import Program, check

OPS = ('&', '|', '-', '>', '^')
ATOMS = tuple(sum(((x >> j) & 1) << x for x in range(64)) for j in range(6))
INITIAL = tuple(9*x for x in range(8))


def make_word(x, swap=0):
    check(0 <= x < 64 and swap in (0, 1))
    edits = [3+2*(i%3+3*((i//3)^swap)) for i in range(6) if x >> i & 1]
    return tuple(edits + [0]*(9-len(edits)) + [15+swap])


def context(word):
    registers = [0]
    for token in word[:-1]:
        if token == 1:
            check(len(registers) < 3)
            registers.append(registers[-1])
        elif token == 2:
            check(len(registers) > 1)
            registers.pop()
        elif token:
            check(3 <= token <= 14)
            bit = 1 << ((token-3)//2)
            registers[-1] = registers[-1] | bit if token & 1 else registers[-1] & ~bit
    check(word[-1] in (15,16))
    x = registers[-1]
    return x if word[-1] == 15 else ((x & 7) << 3) + (x >> 3)


def join(op, a, b):
    return {'&': a & b, '|': a | b, '-': a & ~b, '>': b & ~a, '^': a ^ b}[op]


def mask(tree):
    if type(tree) is int:
        return ATOMS[tree]
    op, a, b = tree
    return join(op, mask(a), mask(b))


def size(tree):
    return 1 if type(tree) is int else size(tree[1]) + size(tree[2])


@lru_cache(None)
def enumerate_syntax(limit=4):
    """One representative per exact function on all reachable final contexts.
    Zero at the all-clear context fixes readout polarity. Disjoint leaves.
    """
    levels = [{}, {m: (1 << j, j) for j, m in enumerate(ATOMS)}]
    for n in range(2,limit+1):
        current = {}
        for i in range(1, n//2+1):
            for a,(left,u) in levels[i].items():
                for b,(right,v) in levels[n-i].items():
                    if left & right or (i == n-i and left > right):
                        continue
                    for op in OPS:
                        current.setdefault(join(op,a,b), (left | right, (op,u,v)))
        levels.append(current)
    return {m:t for level in levels for m,(_,t) in level.items()}


def compile_vm(tree):
    """D01 combinational logic and delayed writes only. No answer lookup."""
    nodes, reads, predicates = [], {}, {}
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x = add('input')
    zero, one = add('constant',0), add('constant',1)
    def eq(code):
        if code not in predicates:
            predicates[code] = add('compare',x,add('constant',code))
        return predicates[code]
    def mux(c, a, b):
        return add('select',c,a,b)
    def register(k):
        if k not in reads:
            base = 3*len(reads)
            now, prev, older = [add('read',base+j) for j in range(3)]
            reads[k] = now
            write = mux(eq(3+2*k),one,mux(eq(4+2*k),zero,now))
            add('write',base,mux(eq(2),prev,write))
            add('write',base+1,mux(eq(1),now,mux(eq(2),older,prev)))
            add('write',base+2,mux(eq(1),prev,older))
        return reads[k]
    def emit(t):
        if type(t) is int:
            check(0 <= t < 6)
            return mux(eq(15), register(t), register((t+3)%6))
        op, a, b = t
        check(op in OPS)
        i, j = emit(a), emit(b)
        if op == '^':
            return mux(add('compare',i,j),zero,one)
        if op == '>':
            i,j = j,i
        if op == '&':
            return mux(add('compare',i,one),j,zero)
        if op == '|':
            return mux(add('compare',i,one),one,j)
        return mux(add('compare',j,zero),i,zero)
    out = emit(tree)
    return Program(dict(initial=[0]*(len(reads)*3),nodes=nodes,out=out)).dump()


def fit(bits, rows):
    counts = [[0,0],[0,0]]
    for x,y in rows:
        counts[bits >> x & 1][y] += 1
    return tuple(int(b>a) for a,b in counts)


def predict(bits, head):
    return (bits if head[1] else 0) | (((1<<64)-1)^bits if head[0] else 0)
