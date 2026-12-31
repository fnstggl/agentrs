"""Exhaustive basis checks and small disjoint engineering exercises."""
import json
import random
import resource
import time
from itertools import permutations
from plotter.review import rival


def read(mode,p,word,h):
    u=v=0
    seen={(0,0)}
    answer=[]
    for j,k in enumerate(word):
        if mode<2:
            value=int(j>mode and word[j-mode-1]==k)
        else:
            a,b=divmod(p[k],7)
            u=(u+a)%7
            v=(v+b)%7
            value=int((u,v) in seen)
            if mode==3 and value:
                seen.remove((u,v))
            else:
                seen.add((u,v))
        answer.append(h^value)
    return answer


def check_basis():
    samples=0
    for n in range(6):
        for prior in permutations(range(2,7),n):
            p=[1,*prior,7]
            p.extend(i for i in range(1,49) if i not in p)
            for m in (2,3):
                for h in (0,1):
                    assert rival.basis(read(m,p,rival.BASIS,h),h)==(m,n+1)
                    samples+=1
    return samples


def normalized(p,other):
    a,b=divmod(p[other],7)
    c,d=divmod(p[0],7)
    lookup={((a*i+c*j)%7,(b*i+d*j)%7):7*i+j for i in range(7) for j in range(7)}
    assert len(lookup)==49
    return [lookup[divmod(v,7)] for v in p]


def trial(mode,seed,parallel=False):
    rng=random.Random(seed)
    if parallel:
        p=[1]+rng.sample(range(2,7),5)+rng.sample(range(7,49),42)
    else:
        p=rng.sample(range(1,49),48)
    h=rng.randrange(2)
    def ask(w):
        return read(mode,p,w,h)
    t=time.process_time()
    row=rival.active(ask)
    elapsed=time.process_time()-t
    x,y=row['x'],row['y']
    assert len(x)==len(y)==len(row['events'])==32
    assert row['work']['moves']==1032
    for i,e in enumerate(row['events']):
        assert e['before']==rival.digest([x[:i],y[:i],x[i]])
    result=dict(seed=seed,mode=mode,parallel=parallel,cpu=elapsed,work=row['work'],
                acquired=rival.digest(row),pre16=row['events'][15],caps={})
    for n in (16,32):
        t=time.process_time()
        (m,v),report=rival.solve(x[:n],y[:n])
        dt=time.process_time()-t
        match=m==mode and (m<2 or normalized(p,report['basis'])==v)
        assert sum(len(w)+2 for w in x[:n])==(488 if n==16 else 1032)
        assert match or (n==16 and (not report['complete'] or report['count']!=1))
        result['caps'][n]=dict(cost=dt,fit=report,correct=match)
    return result


if __name__=='__main__':
    samples=[trial(2+i%2,639559+i,i<2) for i in range(12)]
    print(json.dumps(dict(peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          basis=check_basis(),fixtures=samples),sort_keys=True,
                          separators=(',',':'),allow_nan=False))
