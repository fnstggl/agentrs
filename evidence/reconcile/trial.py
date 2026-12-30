"""Common acquisition, conditional locks, and assessment on new dossiers."""
from pathlib import Path
import json
import resource
import sys
import time
import numpy as np
from work.route import digest, canonical, commit_once
from lab.linkage import decode, compile_match, evaluate, llr, check
from .source import port, goals, systems, KINDS
from .baselines import Problem, order, logistic

BUYERS = ('uniform', 'blind', 'active')


def now():
    return time.process_time(), time.monotonic()


def since(t):
    return [time.process_time()-t[0], time.monotonic()-t[1]]


def acquire(g, k, buyer):
    world = systems(g)[k]
    t = now()
    public, ask, paid = port(world, g)
    data = Problem(public)
    charges = dict(setup=since(t))
    t = now()
    locks = {}
    def freeze(rows):
        nonlocal t
        cap = str(len(rows))
        charges['buy'+cap] = since(t)
        t = now()
        graphs, log = data.select(rows)
        saved = {a: dict(spec=s, key=digest(b.encode()), bytes=len(b.encode()))
                 for a, (s, b) in graphs.items()}
        locks[cap] = dict(graphs=saved, inference=log, prefix=digest(canonical(rows)))
        charges['fit'+cap] = since(t)
        t = now()
    history, events = order(data, ask, buyer, freeze)
    check(paid == history and len(history) == 32 and set(locks) == {'16', '32'})
    charges['end'] = since(t)
    charges['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(pool=public, paid=paid, events=events, locks=locks), charges


def column_scores(proposal, answer, truth):
    """Assessment-only diagnostic. Wiring order is public by output sensor."""
    law, p, q = proposal
    right = int(law == truth[0])
    a = sum(c == d for c, d in zip(p, truth[1], strict=True))
    b = sum(c == d for c, d in zip(q, truth[2])) if right else 0
    exact = (sum((i, j) == (m, n) for i, j, m, n in zip(p, q, truth[1], truth[2]))
             if truth[2] else a)
    return dict(law=right, first=a, second=b, binding=right*exact, natural=int(answer.sum()))


def mark(natural, code, y, posterior):
    pred = natural ^ code
    # Expected conditional accuracy, evaluated on the realized fresh inputs.
    acc = np.where(natural, posterior, 1-posterior)
    opt = np.maximum(posterior, 1-posterior)
    return dict(hits=int(np.sum(pred == y)), decisions=''.join(map(str, pred.tolist())),
                expected=float(acc.sum()), regret=float(np.sum(opt-acc)))


def verify_pool(g, k, tape):
    world = systems(g)[k]
    public, ask, _ = port(world, g)
    check(digest(canonical(public)) == digest(canonical(tape['pool'])))
    for i, v in tape['paid']:
        check(ask(i) == v)
    return world


def judge(g, k, tape):
    t = now()
    world = verify_pool(g, k, tape)
    query, labels = goals(world, g)
    query, labels = np.asarray(query), np.asarray(labels)
    post = logistic(llr(world[:3], query))
    privileged = compile_match(world[:3]).dump()
    truth = evaluate(privileged, query)
    check(np.array_equal(truth, post >= .5))
    oracle = mark(truth, world[-1], labels, post)
    grades = {}
    for n, lock in tape['locks'].items():
        check(lock['prefix'] == digest(canonical(tape['paid'][:int(n)])))
        for arm, saved in lock['graphs'].items():
            spec = saved['spec']
            raw = compile_match(spec).dump()
            check(len(raw.encode()) == saved['bytes'] and digest(raw.encode()) == saved['key'])
            pred = evaluate(raw, query)
            check(np.array_equal(pred, llr(spec, query) >= 0))
            for cap in (16, 32):
                if cap >= int(n):
                    _, _, flip = decode(tape['paid'][:cap])
                    grade = mark(pred, flip, labels, post)
                    grade.update(column_scores(spec, pred, world))
                    grade.update(flip=flip, lock=saved['key'])
                    grades[f'{arm}-{n}-{cap}'] = grade
    return dict(truth=digest(canonical(labels.tolist())), oracle=oracle, scores=grades), since(t)


def run(folder, buyers):
    raw, grades = folder/'base', folder/'scores'
    raw.mkdir(exist_ok=True, parents=True)
    grades.mkdir(exist_ok=True)
    files = ['reconcile/'+n for n in ['source.py', 'trial.py', 'baselines.py', 'assign.py',
                                      'assign.cpp', 'plan.md', 'screen.md']]
    files += ['lab/'+n+'.py' for n in ('graph', 'linkage', 'integer_batch')]+['bookflow/compile.py']
    lock = canonical({p: digest(Path(p).read_bytes()) for p in files})
    for buyer in buyers:
        check(buyer in BUYERS)
        commit_once(raw/f'{buyer}.key', lock)
        for g in range(16):
            for k in KINDS:
                name = f'{g}-{k}-{buyer}.json'
                if not (raw/name).exists():
                    commit_once(raw/name, canonical(acquire(g, k, buyer)))
                if not (grades/name).exists():
                    tape = json.loads((raw/name).read_bytes())[0]
                    commit_once(grades/name, canonical(judge(g, k, tape)))
            print(buyer, g, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:] or BUYERS)
