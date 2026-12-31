"""Recover a short public formula before observing fresh intervention rewards."""
import json
from pathlib import Path
from random import Random
import resource
import sys
import time
import numpy as np
from lab.context_credit import (ACTIONS,index,observations,recover,predict_replacements,sites)
from lab.rollup import trace,check
from work.route import canonical,commit_once,digest
from .lesson_host import investigate


def now():
    return time.process_time(),time.monotonic()


def since(t):
    return [time.process_time()-t[0],time.monotonic()-t[1]]


def lesson(i,idx):
    ask = investigate(i)
    rows = observations(i)
    x = np.array(rows)
    y = np.array([ask(lot) for lot in rows[:16]])
    selected,checked,viable = recover(idx,x[:16],y)
    out = dict(i=i,x=digest(x.astype('i1').tobytes()),y=y.tolist(),solution=selected,
               trials=checked,fits=viable,site=None)
    if selected is not None:
        tree,sign = selected
        forecast = sign*trace(tree,x[16:])
        out['forecast'] = digest(forecast.astype('<i2').tobytes())
        candidates = list(sites(tree))
        if candidates:
            out['site'] = Random(9619102+i).choice(candidates)
            signs,pred = predict_replacements(tree,out['site'],x,y)
            out['signs'] = ''.join('+' if k==1 else '-' for k in signs)
            out['pred'] = digest(pred.astype('<i2').tobytes())
    out['before'] = digest(canonical(out))
    future = np.array([ask(lot) for lot in rows[16:]])
    out['future'] = future.tolist()
    out['verified'] = selected is not None and np.array_equal(forecast,future)
    if out['site'] is not None:
        out['hits'] = (pred==future).sum(axis=(1,2)).tolist()
        out['shifted'] = (pred==np.roll(future,1,axis=0)).sum(axis=(1,2)).tolist()
        check(not out['verified'] or max(out['hits'])==128)
    return out


def generate(root,lo,hi):
    root.mkdir(exist_ok=True,parents=True)
    files = ('rollup/source.py','rollup/lesson_host.py','rollup/practice.py',
             'rollup/practice.md','lab/context_credit.py','lab/rollup.py')
    t = now()
    idx = index()
    cost = since(t)
    commit_once(root/'key',canonical(dict(files={p:digest(Path(p).read_bytes()) for p in files},
                count=sum(map(len,idx.values())),buckets=len(idx),actions=digest(canonical(ACTIONS)))))
    if not (root/f'setup-{lo}-{hi}').exists():
        commit_once(root/f'setup-{lo}-{hi}',canonical(cost))
    for j in range(lo,hi):
        path = root/f'{j}.json'
        if not path.exists():
            t = now()
            data = [lesson(i,idx) for i in range(j*20,(j+1)*20)]
            bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(path,canonical([data,bill]))
        print(j,flush=True)


def finish(root):
    entries = []
    for j in range(500):
        data = json.loads((root/f'{j}.json').read_bytes())[0]
        check([row['i'] for row in data]==list(range(20*j,20*j+20)))
        entries.append(digest(canonical(data)))
    commit_once(root/'index',canonical(entries))
    print(digest(canonical(entries)))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    if len(sys.argv)>2:
        generate(root,*map(int,sys.argv[2:]))
    else:
        finish(root)
