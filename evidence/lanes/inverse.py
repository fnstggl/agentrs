"""Exact layered routing inversion and conditional choice of a single program."""
import ctypes
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
from random import Random
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np

WIDTH = 8
MASKS = tuple(sum(1 << m for m in range(256) if m >> i & 1) for i in range(8))
CODE = 1 << np.arange(0, 24, 3, dtype=np.uint32)
RANK_SEED = 54107832
SEQ = tuple, list


def require(v):
    if not v:
        raise ValueError('invalid routing observations, graph or parameter')


def digest(x):
    return sha256(x if isinstance(x, bytes) else
                  json.dumps(x, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def prepare():
    src = Path(__file__).resolve().with_suffix('.cpp')
    cache = src.parent / '.cache'
    cache.mkdir(exist_ok=True)
    path = cache / ('routing-' + digest(src.read_bytes()) + '.so')
    if not path.exists():
        with TemporaryDirectory(dir=cache) as work:
            tmp = Path(work) / 'plugin.so'
            run(['g++', '-std=c++17', '-O3', '-march=native', '-shared', '-fPIC', str(src),
                 '-o', str(tmp)], env=dict(os.environ, TMPDIR=work), check=True)
            os.replace(tmp, path)
    task = ctypes.CDLL(str(path)).lanes_inverse
    task.argtypes = [ctypes.c_int, np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS'),
                     np.ctypeslib.ndpointer(np.uint32, flags='C_CONTIGUOUS'),
                     ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    task.restype = ctypes.c_char_p
    return task


def valid(graph):
    require(type(graph) in SEQ and 1 <= len(graph) <= 4)
    for k, stage in enumerate(graph):
        require(type(stage) in SEQ and len(stage) == 4)
        taken = []
        for edge in stage:
            require(type(edge) in SEQ and len(edge) == 3 and all(type(v) is int for v in edge))
            i, j, lag = edge
            taken.extend((i, j))
            require(lag == 0 or (lag == 1 and k == len(graph)-1))
        require(sorted(taken) == list(range(8)))


@lru_cache(maxsize=1680)
def wires(s):
    pairs = [(i, (s >> (4*i)) & 15) for i in range(8) if not (s >> (4*i)) & 8]
    return tuple(sorted(pairs, key=min))


def decode(code):
    *stages, delayed = map(int, code)
    return [[[i, j, int(k == len(stages)-1 and (delayed >> i) & 1)] for i, j in wires(s)]
            for k, s in enumerate(stages)]


def threshold(stages):
    x = list(MASKS)
    for pairs in stages:
        for i, j in pairs:
            x[i], x[j] = x[i] & x[j], x[i] | x[j]
    return x


def behavior(x, final):
    # (default current, switched current, strictly larger on preceding wave)
    out = [None]*8
    for i, j, lag in final:
        a, b = x[i], x[j]
        swap = (a & ~b) if lag else 0
        if swap:
            out[i], out[j] = (a, b, swap), (b, a, swap)
        else:
            out[i], out[j] = (a & b, 0, 0), (a | b, 0, 0)
    return tuple(out)


def signature(graph):
    """Exact on every legal pair of waves, including all priorities with ties."""
    valid(graph)
    x = threshold([[(i, j) for i, j, _ in s] for s in graph[:-1]])
    return behavior(x, graph[-1])


def separate(g, h):
    """Construct a binary separating experiment, or return None for equivalent graphs."""
    def first(x):
        return (x & -x).bit_length()-1
    def bits(m):
        return [(m >> k) & 1 for k in range(8)]
    for (a, b, p), (u, v, q) in zip(signature(g), signature(h)):
        if a != u:
            return [bits(0), bits(first(a ^ u))]
        if p != q:
            prev = first(p ^ q)
            left = b if p >> prev & 1 else a
            right = v if q >> prev & 1 else u
            return [bits(prev), bits(first(left ^ right))]
        if b != v:
            return [bits(first(p)), bits(first(b ^ v))]
    return None


def enumerate_codes(rows, *, joins=100_000_000, triples=1_000_000, supports=1_000_000):
    """Packed exact witnesses in search order. A hit cap sets complete=False."""
    require(type(rows) in SEQ and 1 <= len(rows) <= 32)
    for row in rows:
        require(type(row) in SEQ and len(row) == 3)
        for x in row:
            require(type(x) in SEQ and len(x) == 8 and all(type(t) is int and 0 <= t < 8 for t in x))
    require(all(type(v) is int and 1 <= v <= 2**63 for v in (joins, triples, supports)))
    require(supports <= 4_000_000)
    raw = np.empty((supports, 5), np.uint32)
    result = prepare()(len(rows), np.asarray(rows, np.uint8), raw, joins, triples, supports)
    if not result:
        raise RuntimeError('native routing search failed')
    info = json.loads(result)
    codes = raw[:info['completions']].copy()
    info.update(rows=len(rows), complete=not info['stop'], programs=digest(codes.astype('<u4').tobytes()),
                limits=dict(joins=joins, triples=triples, supports=supports))
    return codes, info


def bank(rows, **options):
    """One canonical graph per behavior, weighted by complete compatible program counts."""
    codes, stats = enumerate_codes(rows, **options)
    counts = {}
    previous = None
    threshold_calls = 0
    for raw in codes:
        code = tuple(map(int, raw))
        if code[:3] != previous:
            previous = code[:3]
            x = threshold([wires(s) for s in previous])
            threshold_calls += 1
        stage, delayed = code[-2:]
        key = behavior(x, ((i, j, delayed >> i & 1) for i, j in wires(stage)))
        entry = counts.setdefault(key, [code, 0, 0])
        if code < entry[0]:
            entry[0] = code
        entry[1+int(bool(delayed))] += 1
    records = sorted(counts.values())
    graphs = [decode(c) for c, a, b in records]
    direct = [a for c, a, b in records]
    delayed = [b for c, a, b in records]
    weights = [6*a + b for c, a, b in records]
    require(sum(direct) == stats['direct'] and sum(delayed) == stats['delayed'])
    require(all(signature(g) in counts for g in graphs))
    stats.update(direct_by_class=direct, delayed_by_class=delayed, weights=weights,
                 classes=len(graphs), threshold_calls=threshold_calls,
                 digest=digest(graphs), class_digest=digest([signature(g) for g in graphs]))
    return graphs, stats


def compare(x, i, j):
    a, b = x[:, i], x[:, j]
    x[:, i], x[:, j] = np.minimum(a, b), np.maximum(a, b)


def predict(graphs, queries):
    """Raw final replies [graph, query, lane] given pairs of waves [query, 2, 8]."""
    q = np.asarray(queries)
    require(q.ndim == 3 and q.shape[1:] == (2, 8) and len(q) > 0 and q.dtype.kind in 'iu'
            and q.min() >= 0 and q.max() < 8)
    out = np.empty((len(graphs), len(q), 8), np.uint8)
    for k, graph in enumerate(graphs):
        valid(graph)
        x = np.array(q.reshape(-1, 8), dtype=np.uint8, copy=True)
        for stage in graph[:-1]:
            for i, j, _ in stage:
                compare(x, i, j)
        a, b = x[::2], x[1::2]
        for i, j, lag in graph[-1]:
            if lag:
                mask = a[:, i] > a[:, j]
                b[mask, i], b[mask, j] = b[mask, j], b[mask, i]
            else:
                compare(b, i, j)
        out[k] = b
    return out


@lru_cache(maxsize=1)
def permutations8():
    return np.asarray(list(permutations(range(8))), np.uint8)


def profile(graph, waves):
    """Separate prior switch states from possible current output permutations."""
    x = waves.copy()
    for s in graph[:-1]:
        for i, j, _ in s:
            compare(x, i, j)
    mode = np.zeros(len(x), np.uint8)
    late = []
    for i, j, delay in graph[-1]:
        if not delay:
            compare(x, i, j)
        else:
            mode |= ((x[:, i] > x[:, j]).astype(np.uint8) << len(late))
            late.append((i, j))
    outputs = {}
    for k in np.unique(mode):
        y = x.copy()
        for bit, (i, j) in enumerate(late):
            if int(k) >> bit & 1:
                y[:, [i, j]] = y[:, [j, i]]
        outputs[int(k)] = y @ CODE
    return mode, outputs


def exact_ranking(graphs, weights, waves):
    """Rank over the full Cartesian square, without sampling or flattening the square."""
    n = len(waves)
    profiles = [profile(g, waves) for g in graphs]
    unique = len(graphs)
    scores = [w*n*n for w in weights]
    pair_tests = switches = 0
    for i, (a, outputs) in enumerate(profiles):
        new = True
        for j in range(i):
            b, others = profiles[j]
            # There are at most four prior switch states per admissible graph.
            count = np.bincount(4*a+b)
            switches += n
            same = 0
            for k in np.flatnonzero(count):
                u, v = divmod(int(k), 4)
                matches = int(np.count_nonzero(outputs[u] == others[v]))
                same += matches * int(count[k])
                pair_tests += n
            if same == n*n and new:
                unique -= 1
                new = False
            scores[i] += same*weights[j]
            scores[j] += same*weights[i]
    return scores, dict(primary_classes=unique, ranking_exact=True, design=n*n,
             wave_evaluations=n*len(graphs), prior_comparisons=switches,
             packed_outputs=n*sum(len(y) for _, y in profiles), output_comparisons=pair_tests)


def sample_ranking(graphs, weights):
    n = max(1, min(8192, 2**20 // len(graphs)))
    rng = Random(RANK_SEED)
    q = [[rng.sample(range(8), 8), rng.sample(range(8), 8)] for _ in range(n)]
    y = predict(graphs, q) @ CODE
    # Include the question index when accumulating the frequency of each answer.
    labels = y.astype(np.int64)+(np.arange(n, dtype=np.int64) << 24)
    _, slots = np.unique(labels.ravel(), return_inverse=True)
    mass = np.bincount(slots, weights=np.repeat(weights, n)).astype(np.int64)
    scores = mass[slots].reshape(y.shape).sum(1).tolist()
    return scores, dict(primary_classes=None, ranking_exact=False, design=n, seed=RANK_SEED,
                        wave_evaluations=2*n*len(graphs), packed_outputs=n*len(graphs))


def choose(graphs, weights):
    """Rank supplied classes. The caller determines their conditioning and masses."""
    require(len(graphs) == len(weights) and all(type(w) is int and w > 0 for w in weights))
    require(sum(weights) <= 2**31)
    for g in graphs:
        valid(g)
        require(sum(d for i, j, d in g[-1]) <= 2)
    if len(graphs) <= 1:
        scores = list(weights)
        info = dict(primary_classes=len(graphs), ranking_exact=True, design=1,
                    wave_evaluations=0, packed_outputs=0)
    elif len(graphs) <= 64:
        scores, info = exact_ranking(graphs, weights, permutations8())
    else:
        scores, info = sample_ranking(graphs, weights)
    chosen = max(range(len(scores)), key=lambda i: (scores[i], weights[i]), default=None)
    best = scores[chosen] if chosen is not None else 0
    scale = info['design']*sum(weights)
    info.update(chosen=chosen, scores=scores, scale=scale, ties=scores.count(best),
                agreement=best/scale if scale else None)
    return (None if chosen is None else graphs[chosen]), info


def solve(rows, **options):
    graphs, info = bank(rows, **options)
    graph, stats = choose(graphs, info['weights'])
    return graph, dict(info, **stats)
