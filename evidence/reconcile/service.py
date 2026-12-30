"""Price repeated prefix requests separately from the frozen development scores."""
import json
from pathlib import Path
import sys
from random import Random
import resource
import numpy as np
from lab.exchange import compile_edit, joint_table
from lab.link_value import choose, forecast, offers
from lab.linkage import LEVELS, decode, evaluate
from .assign import fit
from .baselines import Problem, FIXED
from .source import systems, records
from .trial import canonical, digest, commit_once, check, now, since
from .value import practice

ARMS = ('memo', 'permanent', 'fresh', 'em', 'positive', 'incremental')


def serve(arm, memory, pool, paid, query, saved):
    state = json.loads(saved) if saved else {}
    yes, _, code = decode(paid)
    keep = False
    calls = 0
    if state and arm in ('memo', 'permanent'):
        raw = state['raw']
        new = paid[state['n']:]
        keep = arm == 'permanent' or np.array_equal(
            evaluate(raw, [pool[i] for i, _ in new]) ^ code, [v for _, v in new])
    if not keep:
        prob = Problem(pool)
        if arm in ('incremental', 'positive'):
            law = max(prob.base, key=prob.base.get)
            f = prob.f[law]
            cost = np.array(state['total']) if state else np.zeros(f.shape[1:])
            for i in yes[state.get('added', 0):]:
                cost += f[i]
            p, q, *_ = fit(cost)
            calls = 1
            spec = (law, p, q)
            if arm == 'incremental':
                state = dict(added=len(yes), total=cost.tolist())
        else:
            weights = prob.laws(paid)[0]
            law = ('installed', *LEVELS)[weights.argmax()]
            calls = len(LEVELS)
            if law == 'installed':
                spec = FIXED
            else:
                spec, _, log = prob.mixture(paid, law)
                calls += sum(map(len, log))
        edits = []
        if arm in ('fresh', 'memo', 'permanent'):
            moves, _ = offers(spec, pool, paid)
            edits, _ = choose(moves, forecast(memory, moves))
        raw = compile_edit(spec, edits).dump()
    if arm in ('memo', 'permanent'):
        state = dict(raw=raw, n=len(paid))
    guesses = (evaluate(raw, query) ^ code).tolist()
    result = dict(raw=digest(raw.encode()), size=len(raw.encode()), reuse=keep, calls=calls,
                  guesses=guesses)
    return result, canonical(state) if state else b''


def trial(root, g, k, caps, memory):
    tape = json.loads((root/'base'/f'{g}-{k}-active.json').read_bytes())[0]
    workload = {}
    for n in caps:
        workload[n] = records(systems(g)[k], 4250710+64*g+n, 64)
    order = list(ARMS)
    Random(481210+g*64+len(caps)+int(k == 'peak')).shuffle(order)
    out = dict(order=order, arms={}, targets={str(n): y for n, (_, y) in workload.items()})
    for arm in order:
        saved = b''
        total = 0
        failed = False
        steps = {}
        for n, (x, _) in workload.items():
            if failed:
                steps[str(n)] = dict(missed=True)
                continue
            paid = tape['paid'][:n]
            start = now()
            row, saved = serve(arm, memory, tape['pool'], paid, x, saved)
            cpu, wall = since(start)
            total += cpu
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            failed = total > 5 or len(saved) > 4*2**20 or peak > 2**20
            row.update(cpu=cpu, wall=wall, peak=peak, saved=len(saved), missed=failed,
                       prefix=digest(canonical(paid)))
            steps[str(n)] = row
        out['arms'][arm] = steps
    earlier = json.loads((root/'values'/f'{g}-{k}.json').read_bytes())[0]
    for n, y in out['targets'].items():
        for arm in order:
            row = out['arms'][arm][n]
            row['hits'] = 0 if row['missed'] else sum(a == b for a, b in zip(row['guesses'], y, strict=True))
            if row['missed']:
                continue
            if arm in ('fresh', 'em') and int(n) >= 16:
                alias = 'live' if arm == 'fresh' else 'zero'
                check(row['raw'] == earlier[n]['arms'][alias]['raw'])
            ref = out['arms']['positive' if arm == 'incremental' else 'fresh'][n]
            if not ref['missed'] and (arm == 'incremental' or
                        (arm in ('memo', 'permanent') and not row['reuse'])):
                check(row['raw'] == ref['raw'] and row['guesses'] == ref['guesses'])
    return out


def run(root, lo=0, hi=16):
    path = root/'service'
    path.mkdir(exist_ok=True)
    memory = practice(root)[0][10000]
    for law in LEVELS:
        for i in range(1, 33):
            joint_table(law, i)
    for g in range(lo, hi):
        for k in ('range', 'peak'):
            for caps in ((4, 8, 16, 32), (32,)):
                filename = path/f'{g}-{k}-{len(caps)}.json'
                if not filename.exists():
                    commit_once(filename, canonical(trial(root, g, k, caps, memory)))
        print(g, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), *map(int, sys.argv[2:]))
