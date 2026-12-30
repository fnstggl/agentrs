"""Compile the effects of local reassignment without using any later adjudications."""
from pathlib import Path
import json
import sys
import resource
import numpy as np
import torch
from lab.coupling import initialize, logits
from lab.exchange import features, choose, compile_edit, continuous, MOVES
from lab.linkage import check, evaluate, llr, decode
from work.route import canonical, digest, commit_once
from .source import KINDS, goals
from .trial import now, since, verify_pool, mark, logistic
from .baselines import Problem
from .train import key

MODES = dict(initial=('live', 0), after100=('live', 5), after1000=('live', 50),
             single=('single', 500), shuffled=('shuffled', 500), live=('live', 500))


def load(folder):
    models = {}
    for label, (mode, step) in MODES.items():
        src = folder/('train-'+mode)
        net = initialize(mode)
        net.load_state_dict(torch.load(src/f'{step}.pt', weights_only=True))
        if step:
            log = json.loads((src/'steps.json').read_bytes())
            check(key(net) == log[step-1]['sha'])
        models[label] = net.eval()
    return models


def lock(models, data, paid):
    t = now()
    graphs, _ = data.select(paid)
    spec, raw = graphs['em']
    check(compile_edit(spec, []).dump() == raw)
    f, anchor = features(spec, data.x, paid)
    body = dict(pivot=spec, original=digest(raw.encode()), paid=digest(canonical(paid)),
                logratio=anchor.tolist(), feature=digest(f.astype('<f8').tobytes()), arms={})
    costs = dict(pivot=since(t))
    for arm in ('fixed', *models):
        t = now()
        score = anchor if arm == 'fixed' else logits(models[arm], f, anchor)
        edits = choose(score)
        vm = compile_edit(spec, edits)
        obj = vm.dump().encode()
        body['arms'][arm] = dict(choices=edits, score=score.tolist(), bytes=len(obj), nodes=len(vm.ops),
                                 raw=digest(obj), literals=sum(len(a[1]) for op, *a in vm.ops if op=='gather'),
                                 eligible=len(score), rejected=len(score)-len(edits))
        costs[arm] = since(t)
    return body, costs


def exact_move(pivot, target):
    """Post-assessment only. Is the actual binding among the proposed exchanges?"""
    if pivot[0] != target[0]:
        return []
    choices = []
    for ix, (a, b, flags) in enumerate(MOVES[:36 if pivot[0] == 'direct' else 108]):
        p, q = list(pivot[1]), list(pivot[2])
        if flags & 1:
            p[a], p[b] = p[b], p[a]
        if flags & 2:
            q[a], q[b] = q[b], q[a]
        if tuple(p) == target[1] and tuple(q) == target[2]:
            choices.append(ix)
    return choices


def trial(models, folder, group, kind):
    tape = json.loads((folder/'base'/f'{group}-{kind}-active.json').read_bytes())[0]
    start = now()
    data = Problem(tape['pool'])
    charges = dict(setup=since(start))
    saved = {}
    for n in (16, 32):
        saved[str(n)], charges[str(n)] = lock(models, data, tuple(tape['paid'][:n]))
    # The earlier locks and all scoring inputs are first accessed for checking here.
    t = now()
    system = verify_pool(group, kind, tape)
    x, target = goals(system, group)
    x, target = np.asarray(x), np.asarray(target)
    posterior = logistic(llr(system[:3], x))
    for n, entry in saved.items():
        pivot = entry['pivot']
        check(entry['original'] == tape['locks'][n]['graphs']['em']['key'])
        entry['correction'] = exact_move(pivot, system)
        for arm, details in entry['arms'].items():
            edits = details['choices']
            raw = compile_edit(pivot, edits).dump()
            check(digest(raw.encode()) == details['raw'])
            guess = evaluate(raw, x)
            floating = (continuous(pivot, edits, x) >= 0).astype(int)
            details['rounding'] = int((guess != floating).sum())
            details['scores'] = {}
            for cap in (16, 32):
                if cap >= int(n):
                    code = decode(tape['paid'][:cap])[-1]
                    details['scores'][str(cap)] = mark(guess, code, target, posterior)
    charges.update(grade=since(t), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return saved, charges


def run(folder):
    out = folder/'edits'
    out.mkdir(exist_ok=True)
    models = load(folder)
    files = ['lab/'+p+'.py' for p in ('exchange', 'coupling', 'linkage', 'graph', 'integer_batch')]
    files += ['reconcile/'+p+'.py' for p in ('source', 'baselines', 'trial', 'edits', 'assign')]
    files += ['bookflow/compile.py', 'reconcile/assign.cpp', 'reconcile/intervention.md']
    commit_once(out/'key', canonical(dict(models={k: key(m) for k, m in models.items()},
           code={f: digest(Path(f).read_bytes()) for f in files},
           data=digest((folder/'base/active.key').read_bytes()))))
    for g in range(16):
        for kind in KINDS:
            file = out/f'{g}-{kind}.json'
            if not file.exists():
                commit_once(file, canonical(trial(models, folder, g, kind)))
        print(g, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
