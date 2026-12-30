"""Cold solvability pilot. No learner training. Run from evidence/."""
import json
import resource
import time
from random import Random

from lab.scoped import (Program, check, compile_vm, context, enumerate_syntax,
                        fit, make_word, mask, size)
from . import document
from .route import HERE, atomic, canonical, digest

SPACE = enumerate_syntax()
CAPS = (16, 32)


def compatible(rows):
    marked = positives = 0
    flip = rows[0][1]
    for x,y in rows:
        marked |= 1 << x
        positives |= (y ^ flip) << x
    loss = {m: ((m ^ positives) & marked).bit_count() for m in SPACE}
    best = min(loss.values())
    return [m for m,e in loss.items() if e == best], best


def choose(rows, mode):
    options, loss = compatible(rows)
    pool = sorted(set(range(64)) - {x for x,_ in rows})
    def key(x):
        ones = sum(m >> x & 1 for m in options)
        return min(ones, len(options)-ones)
    if mode == 'information':
        x = max(pool,key=key)
    else:
        x = Random(23000+len(rows)).choice(pool)
    return x, dict(classes=len(options), errors=loss, first=options[0],
                   forecasts=[sum(m >> x & 1 for m in options), len(options)])


def evaluate(case, transcript, tree, seed=0):
    vm = Program.load(compile_vm(tree))
    counts = [[0,0],[0,0]]
    for w,y in transcript:
        counts[vm.run(w)[-1]][y] += 1
    head = tuple(int(b>a) for a,b in counts)
    check(head == fit(mask(tree), [(context(w), y) for w,y in transcript]))
    correct = 0
    for x in range(64):
        w = document.fresh(x, seed, 1-(seed%2))
        z = vm.run(w)[-1]
        check(z == (mask(tree) >> x & 1))
        correct += head[z] == document.render(case, w)
    return correct


def trial(case, mode):
    data = document.examples(case, 0)
    rows = [(context(w),y) for w,y in data]
    out = dict(case=case, mode=mode, first=rows[:], probes=[], caps={})
    for n in range(9,33):
        x, pre = choose(rows, mode)
        word = make_word(x)
        check(context(word) == x)
        y = document.buy(case, word)
        data.append((word,y))
        rows.append((x,y))
        out['probes'].append([x,pre,y])
        if n in CAPS:
            pool, errors = compatible(rows)
            if n == 16:
                locked = SPACE[pool[0]]
            out['caps'][str(n)] = dict(compatible=len(pool) if not errors else 0, mistakes=errors,
                locked=evaluate(case,data,locked), pooled=evaluate(case,data,SPACE[pool[0]]),
                oracle=evaluate(case,data,document.references()[case]),
                frozen=evaluate(case,data,SPACE[compatible_small(rows)]),
                words=n, resets=n, replies=n, tokens=10*n, units=12*n,
                scored_classes=len(SPACE)*(n-7), locked_tree=locked, new_tree=SPACE[pool[0]])
    return out


def compatible_small(rows):
    return min(enumerate_syntax(2), key=lambda m: sum(
        ((m>>x & 1) ^ rows[0][1]) != y for x,y in rows))


def report(rows):
    for mode in ('blind','information'):
        for cap in ('16','32'):
            d = [r['caps'][cap] for r in rows if r['mode']==mode]
            print(mode, cap, {k:sum(a[k] for a in d[2:]) for k in ('locked','pooled','frozen','oracle')},
                  'of', 64*len(d[2:]), 'remaining', [z['compatible'] for z in d],
                  'pooled', [a['pooled'] for a in d])
            check(all(z['oracle']==64 for z in d))


if __name__ == '__main__':
    path = HERE/'screen.json'
    if not path.exists():
        before, start = time.process_time(), time.monotonic()
        rows = [trial(i, policy) for i in range(16) for policy in ('blind','information')]
        atomic(path, canonical(dict(rows=rows, cpu=time.process_time()-before,
                    wall=time.monotonic()-start, peak_kib=resource.getrusage(0).ru_maxrss)))
    report(json.loads(path.read_text())['rows'])
