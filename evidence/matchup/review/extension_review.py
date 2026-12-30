"""Replay the conditional comparison. Uses the public native rank routine in isolation."""
import base64
from collections import Counter
from contextlib import contextmanager
import ctypes
from hashlib import sha256
from itertools import combinations
import json
import lzma
import math
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

N = M = 8192
PAIRS = list(combinations(range(8), 2))
TERMS = [(a, b, 0) for a, b in PAIRS]
TERMS += [(a, b, 1) for i, j in PAIRS for a, b in ((i, j), (j, i))]
RATIO = math.comb(6, 3) * 2**3
LIMIT = 512 * 8191


def verify(ok, error):
    if not ok:
        raise ValueError(error)


def serialize(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(data):
    if isinstance(data, np.ndarray):
        data = data.tobytes(order='C')
    return sha256(data if isinstance(data, bytes) else serialize(data)).hexdigest()


def seed(prefix, key):
    return int(digest(['future-ordinal-1', key, prefix])[:16], 16)


def inputs(root, panel):
    """Only the changed stratum and law-independent extension design are retained."""
    checksums = {Path(f).name: h for h, f in
                 (s.split() for s in (root / f'{panel}.sha256').read_text().splitlines())}
    for h in range(8):
        p = root / f'{panel}-{h}.xz.b64'
        raw = p.read_bytes()
        verify(checksums[p.name] == digest(raw), 'archive commitment')
        kept, groups, fixed = [], Counter(), {}
        for line in lzma.decompress(base64.b64decode(raw.strip(), validate=True)).splitlines():
            item = json.loads(line)
            if item['kind'] not in ('same', 'handoff'):
                continue
            g = item['group']
            groups[g] += 1
            v = item['paths']['active'] if panel == 'pilot' else item
            prefix = v['paid'][:16]
            questions = [z[:2] for z in v['paid'][16:]]
            verify(len(prefix) == 16 and prefix[0][0] == prefix[0][1] and prefix[0][2] == 1,
                   'calibration')
            verify(all(type(y) is int and y in (0, 1) for a, b, y in prefix), 'opening bits')
            if panel == 'rivals':
                design = [z[:2] for z in prefix]
                verify(fixed.setdefault(g, design) == design, 'fixed schedule')
            rng = Random(f'AB/schedules/{g}/rebuild')
            planned = [[[rng.randrange(256) for _ in range(5)] for _ in range(2)] for _ in range(16)]
            verify(questions == planned, 'late design does not match independent stream')
            kept.append((prefix, questions))
        gs = [h] if panel == 'pilot' else range(100 + 4*h, 104 + 4*h)
        verify(groups == Counter({g: 2 for g in gs}), 'incomplete changes')
        yield from sorted(kept, key=serialize)


def table(pairs):
    """Difference of plan scores. The last column carries the scalar intercept."""
    plans = np.asarray(pairs)
    verify(plans.ndim == 3 and plans.shape[1] == 2 and plans.shape[2] in (5, 10)
           and plans.dtype.kind in 'iu' and plans.min() >= 0 and plans.max() < 256, 'plans')
    bits = np.unpackbits(plans.astype('uint8')[..., None], axis=3, bitorder='little')
    z = np.empty((len(plans), 86), np.int16)
    z[:, -1] = 1
    z[:, 0] = 0
    z[:, 1:-1] = 0
    for sign, b in ((1, bits[:, 0]), (-1, bits[:, 1])):
        z[:, 0] += sign*b.sum((1, 2), dtype=np.int16)
        for j, (i, k, d) in enumerate(TERMS, 1):
            hits = b[:, :b.shape[1]-d, i] & b[:, d:, k]
            z[:, j] += sign*hits.sum(1, dtype=np.int16)
    return z


@contextmanager
def native(root):
    with TemporaryDirectory(prefix='ab-extension-') as temp:
        dest = Path(temp) / 'search.so'
        subprocess.run(['g++', '-march=native', '-O3', '-shared', '-fPIC', '-std=c++17',
                        str(root/'duo_inverse.cpp'), '-o', str(dest)], check=True,
                       env=dict(os.environ, TMPDIR=temp))
        lib = ctypes.CDLL(str(dest)).duo_inverse
        arr = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        lib.argtypes = [ctypes.c_int, arr, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, arr]
        lib.restype = ctypes.c_char_p
        yield lib


def mixture(lib, prefix, key, n):
    """Independently unpack and mix the two native ranked multisets."""
    data = np.array([[*a, *b, y] for a, b, y in prefix], dtype=np.int32)
    x = table([z[:2] for z in prefix])
    y = data[:, -1]
    raw = np.zeros((2*n, 6), np.int32)
    number = seed(prefix, key)
    meta = json.loads(lib(len(prefix), data, n, 0, number, raw))
    for k in ('agreement', 'vote_agreement', 'ties', 'recommended'):
        meta.pop(k)
    mass = RATIO*meta['direct'] + meta['delayed']
    sizes = [int(meta[k] > 0)*n for k in ('direct', 'delayed')]
    verify(mass > 0 and sizes == [meta['sample_direct'], meta['sample_delayed']], 'support')
    rng = Random('duo posterior/' + str(number))
    order = []
    offset = 0
    for size in sizes:
        block = list(range(offset, offset+size))
        rng.shuffle(block)
        order.append(block[::-1])
        offset += size
    selector = np.array([rng.randrange(mass) >= RATIO*meta['direct'] for _ in range(n)])
    position = np.empty(n, int)
    kept = []
    for v, pool in enumerate(order):
        mask = selector == v
        count = int(mask.sum())
        kept.append(count)
        position[mask] = pool[:count]
    codes = raw[position]
    p, v = np.divmod(codes, 6)
    verify(p.min() >= 0 and p.max() < 28 and np.all(np.diff(p, axis=1) > 0), 'pair identities')
    verify(np.array_equal((v >= 2).sum(1), 3*selector), 'posterior family')
    slots = np.where(v < 2, p, 28 + 2*p + (v >= 4))
    w = np.zeros((n, 84), np.int16)
    signs = 2*(v % 2)-1
    w[np.arange(n)[:, None], slots] = signs
    verify(((x[:, 0] + w@x[:, 1:-1].T >= 0) == y).all(), 'inconsistent world')
    graph = np.concatenate((np.asarray(TERMS)[slots], signs[:, :, None]), axis=2)
    old = int(np.all((x[:, 0] >= 0) == y))
    meta.update(count=n, kept_direct=kept[0], kept_delayed=kept[1], digest=digest(graph.tolist()),
                flip=0, old=old, shortcut=0, rows=len(prefix), seed=number, size=n)
    return w, meta


def answers(w, x):
    return (w@x[:, 1:-1].T >= -x[:, 0])


def regress(w, x):
    # With dyadic sample size, both raw moments and centering are exact before the ridge.
    y = answers(w, x).astype(np.float64)
    q, r = y.mean(0), w.mean(0)
    lhs = y.T@y/len(y) - np.outer(q, q)
    rhs = y.T@w/len(y) - np.outer(q, r)
    lhs[np.diag_indices(len(q))] += .001
    a = np.linalg.solve(lhs, rhs)
    verify(np.max(np.abs(lhs@a - rhs)) < 1e-12, 'ridge residual')
    return a, q, r


def emit(fit, y):
    a, q, r = fit
    estimate = r + (y-q)@a
    k = np.floor((LIMIT-421)/(80.5+10*np.linalg.norm(estimate, ord=1, axis=1)))
    c = np.minimum(k, 16384).astype(np.int64)
    theta = np.rint(np.column_stack((c, c[:, None]*estimate, c*.5))).astype(np.int64)
    bound = np.abs(theta)@np.array([80]+[10]*84+[1], dtype=np.int64)
    verify(np.all(c > 0) and np.max(bound) <= LIMIT, 'compiler range')
    return theta


def counts(w, c, x):
    """Block by world. Reconstruct minority error through centered vote imbalance."""
    design = np.asarray(x, np.float32, order='C')
    truth = np.column_stack((np.ones(len(w)), w, np.zeros(len(w)))).astype(np.float32)
    vote = np.zeros(len(design), np.int32)
    loss = 0
    for i in range(0, len(w), 256):
        t = slice(i, i+256)
        win = design@truth[t].T >= 0
        act = design@c[t].astype(np.float32).T >= 0
        vote += (2*win.sum(1, dtype=np.int32)-win.shape[1])
        loss += int(np.count_nonzero(act != win))
    return (len(design)*len(w)-int(abs(vote).sum()))//2, loss


def replay(lib, prefix, questions):
    x = table(questions)
    train, fit_meta = mixture(lib, prefix, 'fit', N)
    reg = regress(train, x)
    world, world_meta = mixture(lib, prefix, 'world', N)
    verify(all(fit_meta[k] == world_meta[k] for k in ('direct', 'delayed', 'old')), 'count stability')
    y = answers(world, x)
    c = emit(reg, y)
    rng = np.random.Generator(np.random.PCG64(seed(prefix, 'questions')))
    fresh = rng.integers(low=0, high=256, size=(M, 2, 10), dtype=np.int16)
    design = table(fresh)
    low, mistake = counts(world, c, design)
    return dict(prefix=digest(prefix), design=digest(questions), fit=fit_meta, world=world_meta,
                n=N, m=M, regression=list(map(digest, reg)), coefficients=digest(c),
                predictions=digest(y), inputs=digest(fresh), minority=low, error=mistake)


def interval(keys, floor, loss, n=N, m=M):
    """Each independent simulation contributes its full multiplicity to the average."""
    groups = Counter(keys)
    k = len(keys)
    influence = math.fsum((j/k)**2 for j in groups.values())
    scale = influence*(n*(2/n)**2 + m*(1.5/m)**2)
    half = math.sqrt(.5*math.log(2*2/.05)*scale)
    point = (floor-loss)/(n*m*k)
    return dict(count=k, distinct=len(groups), effective=1/influence, minority=floor/(k*n*m),
                cold=loss/(k*n*m), gain=[point, point-half, point+half+.5/math.sqrt(n)])


def check_case(raw, saved):
    verify(set(saved) == set(raw) | {'cpu', 'wall', 'peak', 'train_cpu'}, 'schema')
    for k, v in raw.items():
        verify(serialize(saved[k]) == serialize(v), 'mismatch in ' + k)


def review(root, regenerate):
    published = json.loads((root/'extension.json').read_bytes())
    verify([s['label'] for s in published] == ['pilot', 'rivals'], 'both panels')
    streams, cache = {}, {}
    result = {}
    for report in published:
        panel = report['label']
        keys, total, loss, old = [], 0, 0, 0
        for (prefix, late), saved in zip(inputs(root, panel), report['rows'], strict=True):
            key = digest(prefix)
            for tag in ('fit', 'world', 'questions'):
                name = key, tag
                verify(streams.setdefault(seed(prefix, tag), name) == name, 'seed collision')
            if key not in cache:
                cache[key] = regenerate(prefix, late)
            raw = cache[key]
            verify(raw['prefix'] == key and raw['design'] == digest(late), 'conditioning mismatch')
            check_case(raw, saved)
            total += raw['minority']
            loss += raw['error']
            old += raw['fit']['old']
            keys.append(key)
        estimates = dict(interval(keys, total, loss), old=old)
        for k, v in estimates.items():
            verify(np.allclose(report[k], v, atol=1e-14, rtol=0), k + ' not reproduced')
        result[panel] = dict(estimates, conditional_rows=digest([cache[k] for k in keys]),
                             minority_count=total, cold_errors=loss)
    result['unique_streams'] = len(streams)
    result['replayed_posterior_samples'] = 2*len(cache)*N
    result['replayed_world_question_pairs'] = len(cache)*N*M
    return result


if __name__ == '__main__':
    root = Path(sys.argv[1] if len(sys.argv) > 1 else 'matchup')
    with native(root) as lib:
        report = review(root, lambda u, v: replay(lib, u, v))
    print(json.dumps(report, indent=2, sort_keys=True))
