"""Forecast a grid of future effects. Record the actual purchases separately."""
from pathlib import Path
from random import Random
import resource
import sys
import numpy as np
from lab.bindings import unpack,fields
from lab.prefill import probe,check
from rollup.practice import now,since,finish
from work.route import commit_once,canonical,digest
from .small import investigate,size
from .inquiry import charges


def schedule(i,n):
    rng = Random(16896350+i)
    keys = range(3*n)
    pair = rng.sample(keys,2)
    early = [[1],[1,12]]
    for j in range(14):
        b = rng.choice(keys)
        if i%3==0:
            writers = pair
        elif i%3==1:
            writers = rng.choices(keys,k=rng.choice([1,2,2,2]))
        else:
            writers = [rng.choice(pair),rng.choice(keys)]
        if j%3==0:
            vals = [2,4]
        elif j%3==1:
            vals = [rng.randint(1,6),rng.randint(1,6)]
        else:
            vals = [rng.randrange(7),rng.randrange(7)]
        early.append(probe(list(zip(writers,vals)),b))
    w,r = rng.sample(keys,4),rng.sample(keys,4)
    future = [probe([(u,2)],b) for u in w for b in r]
    return early,w,r,future


def lesson(i):
    n = size(i)
    ask = investigate(i)
    x,w,r,q = schedule(i,n)
    y = [ask(a) for a in x]
    flag,shift,*items = unpack(x,y)
    check(shift==0)
    data = fields(*items,width=3*n,slots=n)
    signals = data[:,:,r,0][:,w,:]
    chance = (1./(1.+(n-1)*np.exp(-signals))).mean(0)
    row = dict(i=i,slots=n,x=x,y=y,w=w,r=r,q=q,forecast=chance.tolist(),bill=charges(x+q))
    row['before'] = digest(canonical(row))
    row['future'] = [ask(a) for a in q]
    return row


def generate(root,lo,hi):
    check(0<=lo<hi<=500)
    root.mkdir(exist_ok=True,parents=True)
    files = ('prefill/practice.md','prefill/small.py','prefill/lessons.py','prefill/host.py',
             'prefill/inquiry.py','lab/prefill.py','lab/bindings.py','lab/infix.py','infix/host.py',
             'rollup/practice.py','work/route.py')
    commit_once(root/'key',canonical({p:digest(Path(p).read_bytes()) for p in files}))
    for j in range(lo,hi):
        path = root/f'{j}.json'
        if not path.exists():
            t = now()
            data = [lesson(i) for i in range(j*20,(j+1)*20)]
            bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(path,canonical([data,bill]))
        print(j,flush=True)


if __name__=='__main__':
    root = Path(sys.argv[1])
    if len(sys.argv)>2:
        generate(root,*map(int,sys.argv[2:]))
    else:
        finish(root)
