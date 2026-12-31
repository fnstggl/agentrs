"""Independent numerical replay of the short paired-edit lessons. No project imports."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

OPS = (np.add, np.subtract, np.minimum, np.maximum)
TERMS = [(f, i, j) for i, j in product(range(6), repeat=2) for f in OPS
         if i <= j or f == np.subtract]
SITES = tuple(combinations(range(4), 2))
WIRES = np.array(list(product(range(-1, 2), range(-1, 3))))
RAW = np.array(list(product(range(6), repeat=4)))
SOURCES = ('intervals/joint.md', 'intervals/small.py', 'intervals/lessons.py',
           'intervals/host.py', 'intervals/alternatives.cpp', 'lab/paired_edits.py',
           'lab/interval_fit.py', 'lab/intervals.py', 'lab/capture.py', 'lab/context_credit.py',
           'lab/rollup.py', 'capture/host.py', 'rollup/practice.py')


def require(flag, label):
    if not flag:
        raise ValueError(label)


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(x):
    return sha256(x).hexdigest()


def stamp(x):
    return digest(encode(x))


def design(i):
    x = np.zeros((32, 8, 6), dtype=np.int16)
    x[1, 7] = 3
    x[2:] = np.random.default_rng(14896350+i).integers(-3, 4, size=(30, 8, 6))
    return x


def observe(i, x):
    # Used only to reconstruct the two actual batches of public responses.
    r = Random(14796350+i)
    terms = []
    for _ in range(4):
        l, k = r.sample(range(6), 2)
        terms.append(r.choice(OPS)(x[..., l], x[..., k]))
    cascade, orientation = bool(r.randrange(2)), (-1)**r.randrange(2)
    a = b = np.zeros(len(x), dtype=np.int64)
    answers = []
    for g, p, h, q in zip(*(v.T for v in terms)):
        u = np.where(g > (0 if cascade else b), p, p+a)
        v = np.where(h > (u if cascade else a), q, q+b)
        answers.append(orientation*(u-v))
        a, b = u, v
    return np.column_stack(answers).astype(np.int16)


def inventory(x):
    # [tick, expression, purchase]
    columns = x.transpose(2, 1, 0)
    combined = [op(columns[l], columns[r]) for op, l, r in TERMS]
    return np.ascontiguousarray(np.stack([*columns, *combined], axis=1))


def signed_costs(v, y, ids, wire):
    # All candidates start from empty interval totals for each purchase.
    a = b = 0
    plus = minus = 0
    r, s = wire
    for tick, target in zip(v, y.T, strict=True):
        if ids is RAW:
            c = tick[:6]
            g, p = c[:, None, None, None], c[None, :, None, None]
            h, q = c[None, None, :, None], c[None, None, None, :]
        else:
            g, p, h, q = tick[ids.T]
        u = p+a*(g <= (a, b, 0)[r])
        a, b = u, q+b*(h <= (a, b, u, 0)[s])
        plus = plus+abs(a-b-target)
        minus = minus+abs(a-b+target)
    return np.column_stack((plus.sum(-1).ravel(), minus.sum(-1).ravel())).astype('<i4')


def all_wires(v, y, model):
    a = b = np.zeros((len(WIRES), len(y)), dtype=np.int16)
    plus = minus = 0
    r, s = WIRES.T
    for tick, target in zip(v, y.T, strict=True):
        g, p, h, q = tick[model[:4]]
        u = p+a*(g <= np.where(r[:, None] < 0, 0, np.where(r[:, None] == 0, a, b)))
        threshold = np.where(s[:, None] == 2, u, np.where(s[:, None] == 1, b,
                              np.where(s[:, None] == 0, a, 0)))
        a, b = u, q+b*(h <= threshold)
        plus, minus = plus+abs(a-b-target), minus+abs(a-b+target)
    return np.column_stack((plus.sum(1), minus.sum(1))).astype('<i4')


def predictions(v, ids, wire):
    r, s = wire
    a = b = 0
    result = []
    for tick in v:
        g, p, h, q = tick[ids.T]
        u = np.where(g > (a, b, 0)[r], p, a+p)
        a, b = u, np.where(h > (a, b, u, 0)[s], q, b+q)
        result.append(a-b)
    return np.stack(result, axis=-1)


def record(costs):
    best = int(costs.argmin()//2)
    return [best, int(costs[best].min()), digest(costs.tobytes())]


def prices(v, y, model, site):
    ids = np.tile(model[:4], (v.shape[1], 1))
    ids[:, site] = np.arange(len(ids))
    return signed_costs(v, y, ids, model[4:])


def start(v, y):
    wiring = ((-1, 2), (1, 0))
    scores = np.concatenate([signed_costs(v, y, RAW, edge) for edge in wiring])
    steps = [record(scores)]
    best, loss, _ = steps[0]
    law, args = divmod(best, len(RAW))
    model = RAW[args].tolist()+list(wiring[law])
    for site in (1, 3, 0, 2, 4):
        if site == 4:
            scores = all_wires(v, y, model)
        else:
            scores = prices(v, y, model, site)
        steps.append(record(scores))
        first, value, _ = steps[-1]
        require(value <= loss, 'missing parent')
        if value < loss:
            if site == 4:
                model[4:] = WIRES[first].tolist()
            else:
                model[site] = first
            loss = value
    return model, loss, steps


def shortlist(v, y, model, site, rng):
    prices_here = prices(v, y, model, site)
    best, value, checksum = record(prices_here)
    losses = prices_here.min(axis=1).tolist()
    reps = {}
    for i in sorted(range(len(losses)), key=losses.__getitem__):
        reps.setdefault(v[:, i].tobytes(), i)
    del reps[v[:, model[site]].tobytes()]
    rest = list(reps.values())
    extra = rng.choice(rest[12:], size=4, replace=False).tolist()
    indices = rng.permutation(rest[:12]+extra).tolist()
    return indices, dict(single=best, loss=value, costs=checksum, unique=len(rest))


def paired(model, sites, choices):
    ids = np.tile(model[:4], (256, 1))
    ids[:, list(sites)] = np.array(list(product(*choices)))
    return ids


def commit(i, x, y):
    signals = inventory(x)
    v = signals[:, :, :16]
    model, loss, steps = start(v, y)
    rng = np.random.default_rng(14996350+i)
    sites = SITES[rng.integers(6)]
    options, receipts = zip(*(shortlist(v, y, model, site, rng) for site in sites))
    ids = paired(model, sites, options)
    cost = signed_costs(v, y, ids, model[4:])
    polarity = 1-2*cost.argmin(1)
    forecast = predictions(signals[:, :, 16:], ids, model[4:])*polarity[:, None, None]
    row = dict(i=i, x=digest(x.astype('i1').tobytes()), y=y.tolist(), parent=model,
               steps=steps, loss=loss, sites=list(sites), ids=list(options), singles=list(receipts),
               errors=digest(cost.tobytes()), signs=''.join('+' if k == 1 else '-' for k in polarity),
               forecast=digest(forecast.astype('<i2').tobytes()))
    row['before'] = stamp(row)
    return row, forecast, cost


def check(i, row):
    x = design(i)
    observed = observe(i, x[:16])
    prefix, forecast, cost = commit(i, x, observed)
    for name, value in prefix.items():
        require(row[name] == value, f'{i} {name}')
    later = observe(i, x[16:])
    exact = forecast == later
    prefix.update(future=later.tolist(), last=exact[:, :, 7].sum(1).tolist(),
                  hits=exact.sum((1, 2)).tolist())
    require(encode(row) == encode(prefix), f'{i} realized utility or extra fields')
    return cost

def verify(root):
    src = json.loads((root/'key').read_bytes())
    require(src == {name: digest(Path(name).read_bytes()) for name in SOURCES}, 'source fingerprint')
    index = json.loads((root/'index').read_bytes())
    require(len(index) == 500, 'index length')
    counts = Counter()
    pairs = Counter()
    ids = set()
    for j in range(500):
        chunk, _ = json.loads((root/f'{j}.json').read_bytes())
        require(len(chunk) == 20 and stamp(chunk) == index[j], 'chunk commitment')
        for k, row in enumerate(chunk):
            i = 20*j+k
            cost = check(i, row)
            pairs[''.join(map(str, row['sites']))] += 1
            ids.add(row['x'])
            counts.update(investigations=1, inquiries=32, measured_ticks=256,
                          site_options=2*16, joint=len(cost),
                          cost_pairs=len(RAW)*2+6*(len(TERMS)+6)+len(WIRES)+len(cost),
                          forecasts=len(cost)*128, labels=len(cost)*2,
                          negative=row['signs'].count('-'),
                          sign_ties=int((cost[:, 0] == cost[:, 1]).sum()),
                          exact_start=int(row['loss'] == 0), exact_joint=int(cost.min() == 0),
                          perfect_later=int(max(row['hits']) == 128),
                          perfect_last=int(max(row['last']) == 16),
                          flat_hits=int(len(set(row['hits'])) == 1),
                          flat_last=int(len(set(row['last'])) == 1),
                          last_matches=sum(row['last']), all_matches=sum(row['hits']))
    return dict(summary=counts, pairs=pairs, designs=len(ids), index=stamp(index), sources=stamp(src))


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])), separators=(',', ':'), sort_keys=True))
