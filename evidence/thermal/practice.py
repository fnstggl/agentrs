"""Counterfactual practice. Generator has no learned-policy dependency."""
from pathlib import Path
from random import Random
import io
import json
import resource
import sys
from time import process_time,monotonic
import numpy as np
from lab.graph import check
from work.route import atomic,canonical,commit_once,digest
from . import host
from .local import sha
from .sim import Trial,BASE,proposals
from .pair import propose,resolve

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
HISTORIES=range(4)
BLOCK=20


def draw(h,i,held=False):
    key=f'pair/{int(held)}/{h}/{i}'
    rng=Random(key)
    w=[1,1,2,2,3,3,4,4]
    rng.shuffle(w)
    b=rng.randint(-8,8)
    noisy=bool(rng.getrandbits(1))
    count=8 if held else rng.randint(2,5)
    active=rng.sample(range(8),count)
    lag=set(rng.sample(active,(3 if held else 1) if rng.getrandbits(1) else 0))
    z=BASE.tolist()
    for j in active:
        z[j]=rng.sample([k for k in range(8) if k!=j],2)+[int(j in lag)]
    return key,w,b,noisy,z


def start(rows,w,noisy,depth):
    trial=Trial(rows,w,noisy)
    g=BASE.copy()
    score=trial.score([g])[0]
    history=[]
    for k in range(depth):
        if score<1e6:
            break
        pool=proposals(g)
        costs=trial.score(pool)
        i=int(costs.argmin())
        if not costs[i]<score:
            break
        g,score=pool[i],costs[i]
        history.append(i)
    return g,dict(steps=history,meter=dict(trial.meter))


def private_tapes(key,w,b,noisy,z):
    ws=host.stream(key,'calibration',24)
    ask=host.instrument(z,w,b,host.noise(key,noisy,24))
    return [[x,ask(x)] for x in ws]


def example(h,i,held=False):
    key,w,b,noisy,z=draw(h,i,held)
    rows=private_tapes(key,w,b,noisy,z)
    g,trace=start(rows[:8],w,noisy,i%3)
    features=propose(rows[:8],w,noisy,g)
    label,cost=resolve(features,rows[8:],w,noisy)
    total=trace['meter']['frames']+features.spent['frames']+cost['frames']
    meta=dict(key=key,input=sha(rows[:8]),future=sha(rows[8:]),initial=g.tolist(),steps=trace,
        frames=total,choices=sha(features.tokens.tolist()),noisy=noisy,purchases=len(rows))
    if held:
        return features,label,meta
    return features.context+label,meta


def shard(h,j):
    return TMP/f'credit-{h}-{j}.npz'


def generate(h,j):
    p=shard(h,j)
    note=p.with_suffix('.json')
    tick,t=process_time(),monotonic()
    if p.exists():
        check(digest(p.read_bytes())==json.loads(note.read_bytes())['file'])
        return
    rows=[example(h,i) for i in range(j*BLOCK,(j+1)*BLOCK)]
    data,details=zip(*rows)
    buf=io.BytesIO()
    np.savez(buf,*[np.stack(k) for k in zip(*data,strict=True)])
    raw=buf.getvalue()
    record=dict(h=h,j=j,file=digest(raw),details=details,wall=monotonic()-t,
                cpu=process_time()-tick,peak=resource.getrusage(0).ru_maxrss)
    atomic(note,canonical(record))
    commit_once(p,raw)


def arrays(h,j):
    p=shard(h,j)
    note=json.loads(p.with_suffix('.json').read_bytes())
    raw=p.read_bytes()
    check(note['h']==h and note['j']==j and digest(raw)==note['file'])
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        return tuple(z[f'arr_{i}'] for i in range(7)),note


def run(h,n=1000):
    check(h in HISTORIES and n%100==0)
    TMP.mkdir(exist_ok=True)
    for j in range(n//BLOCK):
        generate(h,j)
        if (j+1)*BLOCK%100==0:
            print(h,(j+1)*BLOCK,flush=True)


if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
