"""Implement the prespecified random-first fallback without overwriting the live fallback."""
import numpy as np
from pathlib import Path
import resource,sys
from work.route import canonical,commit_once,digest
from rollup.practice import now,since
from .late import KINDS,answers,goals,load,measure,check


def run(root):
    original = root/'late'
    out = root/'random-again'
    out.mkdir(exist_ok=True)
    tag = {p:digest(Path(p).read_bytes()) for p in ('receiver/random_again.py','receiver/late.md',
                                                    'receiver/late.py','receiver/repair.md','receiver/deploy.py')}
    check(len(list(original.glob('*.json')))==80)
    commit_once(out/'key',canonical(dict(source=tag,earlier=load(original/'key'))))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            if (out/name).exists():
                continue
            t = now()
            source = load(original/name)[0]
            tape = load(root/'buy'/'seek'/name)[0]['tape']
            q = goals(g)
            truth = np.asarray(answers(g,k,q))
            rows = dict(earlier=digest(canonical(source)))
            for v,block in source['arms'].items():
                n = int(v)
                pos = block['state']['random']['take']
                m = source['original']['random'][0 if pos is None else pos]
                s,_ = measure(m,tape['x'][:n],tape['y'][:n],q,truth)
                if pos is not None:
                    check(s==block['scores']['rescue-random'])
                rows[v] = s
            bill = dict(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(out/name,canonical([rows,bill]))
    print('checked',len(list(out.glob('*.json'))))


if __name__=='__main__':
    run(Path(sys.argv[1]))
