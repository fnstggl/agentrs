"""Stronger open-loop controls with no target access while planning."""
from time import process_time_ns
from random import Random
from collections import Counter
from pathlib import Path
import sys,json
from .workflow_study import train,restart,KINDS
from .workflow import calibrate,ALL
from .worlds.workflow import device,catalog
from .stream_crosscheck import count
from .stream_verify import _fit,_score,_verify_export
from .stream_session import deploy,randoms
from test_stream_edit import trace

def coverage():
    # Euler tour on ordered pairs.
    left={(x,y):list(range(4)) for x in range(4) for y in range(4)}
    stack=[(0,0)]
    tour=[]
    while stack:
        v=stack[-1]
        if left[v]:
            stack.append((v[1],left[v].pop()))
        else:
            tour.append(stack.pop())
    w=[v[0] for v in reversed(tour)]+[tour[0][1]]
    assert len(set(zip(w,w[1:],w[2:])))==64
    return [w[i:i+10] for i in range(0,64,8)]

def fit(counts,h):
    t=process_time_ns()
    r=Random(f'blind-workflow/{h}')
    virtual=[]
    for _ in range(256):
        n=r.randint(2,6)
        g=[[0,0,0,1]]+[r.choices(range(n),k=4) for _ in range(n-1)]
        sig=[(0,1,2,r.randrange(3))]+r.choices(ALL,counts,k=n-1)
        virtual.append((g,sig))
    used=[0]*len(virtual)
    script=[]
    for j in range(8):
        options=[]
        for i in range(96):
            w=r.choices([0,1,2,3,3] if i%2 else range(4),k=10)
            flags=[]
            pred=Counter()
            for (g,sig),mask in zip(virtual,used):
                q=v=0
                for a in w:
                    mask|=1<<(4*q+a)
                    v=3*v+sig[q][a]
                    q=g[q][a]
                flags.append(mask)
                pred[v]+=1
            options.append((sum(m.bit_count() for m in flags),-sum(i*i for i in pred.values()),w,flags))
        _,_,w,used=max(options)
        script.append(w)
    return script,process_time_ns()-t

def run(root,h):
    priors,info=train(h)
    script,ns=fit(info['counts'],h)
    plans={'trained':script,'cycle':coverage()}
    with (root/f'blind{h}.jsonl').open('x') as f:
        print(json.dumps(dict(history=h,plans=plans,cpu_ns=ns,virtual_steps=256*96*8*10)),file=f)
        for i in range(8):
            seed=52000000+100*h+i
            for k in KINDS:
                b,t,w=device(seed,k,catalog(h)[int(k=='foreign')])
                row=dict(seed=seed,kind=k,arms={})
                for a,plan in plans.items():
                    d=[(x,trace(t,x)) for x in w+plan+randoms(f'wf-late/{seed}',16,12)]
                    g,work=restart(calibrate(b,d[:8]),d[:16],priors['joint'],'fresh')
                    scores={}
                    for n in (16,32):
                        v=count(g,d[:n],t)
                        y=_fit(g,d[:n])
                        assert _score(g,y,t)==v[:2]
                        _verify_export(deploy(g,d[:n]),g,y,[x for x,_ in d],False)
                        scores[str(n)]=v
                    row['arms'][a]=dict(graph=g,work=work,scores=scores)
                print(json.dumps(row,separators=(',',':')),file=f,flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    run(Path(sys.argv[1]),int(sys.argv[2]))
