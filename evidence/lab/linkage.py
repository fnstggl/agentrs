"""D01 deployment for fixed report matchers. The orientation is fitted separately."""
import numpy as np
from bookflow.compile import Emitter
from lab.graph import Program, check
from lab.integer_batch import run

LEVELS = {'direct': (4, 4, 4, 4), 'range': (4, 6, 4, 2), 'peak': (1, 3, 5, 7)}
WEIGHTS = {'direct': ((1, 1, 1, 1), 5), 'range': ((6, 5, 6, 8), 26), 'peak': ((21, 15, 12, 10), 56)}


def prepare(e, history):
    # Only a public row clock and raw cells. The last packed token is current.
    phase, _ = e.clock(18)
    token = e.node('input')
    def latch(j):
        return e.latch(e.eq(phase, e.literal(j)), token)
    prior = [latch(i) for i in range(9)] if history else None
    current = [latch(9+i) for i in range(8)]+[token]
    def unpack(shift):
        table = tuple((i//shift) % 4 for i in range(64))
        return [e.gather(x, table) for x in current]
    return prior, unpack(1), unpack(4), unpack(16)


def compile_match(spec):
    law, p, q = spec
    check(law in LEVELS and sorted(p) == list(range(9)) and
          sorted(q) == ([] if law == 'direct' else list(range(9))))
    e = Emitter()
    h, x, y, obs = prepare(e, law == 'peak')
    weights, cutoff = WEIGHTS[law]
    zero = e.literal(0)
    score = zero
    for j, i in enumerate(p):
        z = x[i]
        if law != 'direct':
            other = (y if law == 'range' else h)[q[j]]
            idx = e.add(e.node('affine', z, 4, 0), other)
            table = tuple(abs(a-b) if law == 'range' else max(a, b)
                          for a in range(4) for b in range(4))
            z = e.gather(idx, table)
        inc = e.choose(e.eq(z, obs[j]), e.gather(obs[j], weights), zero)
        score = e.add(score, inc)
    return e.finish(e.gather(score, tuple(int(i >= cutoff) for i in range(9*max(weights)+1))))


def decode(paid):
    check(len(paid) >= 2 and [j for j, _ in paid[:2]] == [0, 1] and
          paid[0][1] == 1-paid[1][1] and len({j for j, _ in paid}) == len(paid))
    check(all(j in range(48) and v in (0, 1) for j, v in paid))
    code = paid[1][1]
    return [j for j, v in paid[2:] if v != code], [j for j, v in paid[2:] if v == code], code


def inputs(rows):
    x = np.asarray(rows)
    check(x.ndim == 3 and x.shape[1:] == (4, 9) and x.dtype.kind == 'i' and
          x.min() >= 0 and x.max() <= 3)
    return np.concatenate((x[:, 0], x[:, 1]+4*x[:, 2]+16*x[:, 3]), axis=1)


def evaluate(raw, rows):
    vm = Program.load(raw)
    check(vm.dump() == raw)
    out = run(vm, inputs(rows))[:, -1]
    check(np.all((out == 0) | (out == 1)))
    return out


def signals(spec, rows):
    law, p, q = spec
    h, x, y, _ = np.asarray(rows).transpose(1, 0, 2)
    z = x[:, p]
    if law == 'range':
        z = np.abs(z-y[:, q])
    if law == 'peak':
        z = np.maximum(z, h[:, q])
    return z


def llr(spec, rows):
    b = np.asarray(rows)[:, 3]
    gains = np.log1p(24/np.array(LEVELS[spec[0]]))
    return 9*np.log(.4) + (gains[b]*(b == signals(spec, rows))).sum(axis=1)
