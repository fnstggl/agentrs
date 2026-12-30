"""Cold inference under incomplete labelling. Save single-decision and unrestricted results."""
from pathlib import Path
import json
import resource
import sys
import numpy as np
from .sampling import estimate, predict
from .source import goals, KINDS
from .trial import (BUYERS, now, since, verify_pool, mark, column_scores, evaluate, llr,
                    compile_match, check, logistic, decode, canonical, digest, commit_once)


def one(folder, g, k, buyer):
    name = f'{g}-{k}-{buyer}.json'
    src = folder/'base'/name
    tape = json.loads(src.read_bytes())[0]
    def freeze(paid):
        start = now()
        spec, data, cost = estimate(np.asarray(tape['pool']), paid)
        raw = compile_match(spec).dump()
        body = dict(spec=spec, raw=digest(raw.encode()), length=len(raw.encode()),
                    paid=digest(canonical(paid)), posterior=data)
        times = {t: cost.pop(t) for t in ('cpu_sampler', 'cpu_projection')}
        body['work'] = cost
        return body, dict(times, elapsed=since(start))
    locks, costs = {}, {}
    for n in ('16', '32'):
        locks[n], costs[n] = freeze(tape['paid'][:int(n)])
    start = now()
    world = verify_pool(g, k, tape)
    query, y = goals(world, g)
    x, y = np.array(query), np.array(y)
    oracle = logistic(llr(world[:3], x))
    for n, z in locks.items():
        spec = z['spec']
        raw = compile_match(spec).dump()
        check(z['raw'] == digest(raw.encode()))
        natural = evaluate(raw, x)
        check(np.array_equal(natural, llr(spec, x) >= 0))
        z['scores'] = {}
        for j in (16, 32):
            if j >= int(n):
                _, _, code = decode(tape['paid'][:j])
                outcome = mark(natural, code, y, oracle)
                outcome.update(column_scores(spec, natural, world))
                z['scores'][str(j)] = outcome
        p = predict(z['posterior'], x)
        check(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1)
        z['mixture'] = dict(mark((p >= .5).astype(int), code, y, oracle),
                            brier=float(np.square(p-(y ^ code)).mean()), vector=digest(p.astype('<f8').tobytes()))
    costs['judge'] = since(start)
    costs['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return locks, costs


def run(folder, buyers):
    out = folder/'post'
    out.mkdir(exist_ok=True)
    files = ('reconcile/post.py', 'reconcile/source.py', 'reconcile/trial.py', 'lab/linkage.py',
             'reconcile/sampling.cpp', 'reconcile/sampling.py', 'reconcile/baselines.py',
             'lab/integer_batch.py', 'lab/graph.py', 'bookflow/compile.py')
    for b in buyers:
        check(b in BUYERS)
        lock = dict(src={f: digest(Path(f).read_bytes()) for f in files},
                    data=digest((folder/'base'/f'{b}.key').read_bytes()))
        commit_once(out/(b+'.key'), canonical(lock))
        for g in range(16):
            for k in KINDS:
                file = out/f'{g}-{k}-{b}.json'
                if not file.exists():
                    commit_once(file, canonical(one(folder, g, k, b)))
            print(g, b, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:] or BUYERS)
