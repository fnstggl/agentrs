"""Pooled survivor reranking at 32 with all costs carried over."""
from pathlib import Path
import json
import resource
import sys
import numpy as np
from lab.rollup import trace, orientation
from work.route import canonical, commit_once, digest
from .trial import freeze,deploy,verify,now,since,BUYERS,check
from .source import KINDS


def choose(x,y,bank):
    x, y = np.asarray(x), np.asarray(y)
    check(len(x)==len(y)==32)
    choices = []
    for n in ('32','16'):
        for i,tree in enumerate(bank[n]['survivors']):
            sign,errs = orientation(trace(tree,x),y)
            choices.append([n,i,sign,min(errs)])
    index = min(range(len(choices)),key=lambda i:choices[i][3])
    n,i,sign,loss = choices[index]
    check(loss<=bank['32']['costs'][0])
    return dict(choices=choices,index=index,graph=freeze(bank[n]['survivors'][i]),
                evidence=digest(canonical([x.tolist(),y.tolist()])))


def trial(src,g,k):
    tape,cost = json.loads(src.read_bytes())
    t = now()
    decision = choose(tape['x'],tape['y'],tape['bank'])
    extra = since(t)
    t = now()
    decision['grade'] = deploy(decision['graph'],32,*verify(g,k,tape))['32']
    charges = dict(search16=cost['fit16'],search32=cost['fit32'],pool=extra,
                   grade=since(t),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return decision,charges


def run(root,buyer):
    check(buyer in BUYERS)
    p = root/'union'/buyer
    p.mkdir(exist_ok=True,parents=True)
    files = ['rollup/union.md','rollup/union.py','rollup/trial.py','lab/rollup.py']
    commit_once(p/'key',canonical(dict(base=digest((root/buyer/'key').read_bytes()),
                                      files={f:digest(Path(f).read_bytes()) for f in files})))
    for g in range(16):
        for k in KINDS:
            dest = p/f'{g}-{k}.json'
            if not dest.exists():
                commit_once(dest,canonical(trial(root/buyer/dest.name,g,k)))
        print(buyer,g,flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]),sys.argv[2])
