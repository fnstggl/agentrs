"""Scoped prediction ceilings for fixed purchases, on independent synthetic data."""
import ctypes as C
from pathlib import Path
from math import log,fsum,sqrt
from random import Random
import json
import sys

CHOICES=(-2,-1,1,2)


def library(path):
    lib=C.CDLL(str(Path(path).resolve()))
    u=C.POINTER(C.c_uint8)
    lib.run_queue.argtypes=[C.c_int,C.c_int,C.POINTER(C.c_int8),u,u,C.POINTER(C.c_double)]
    lib.run_queue.restype=C.c_int
    return lib


def evaluate(lib,undo,block,beta,paid,goal):
    if (len(beta),len(paid),len(goal))!=(14,384,24):
        raise ValueError('shapes')
    buf=(C.c_double*960)()
    peak=lib.run_queue(undo,block,(C.c_int8*14)(*beta),(C.c_uint8*384)(*paid),
                       (C.c_uint8*24)(*goal),buf)
    if peak<0:
        raise ValueError('malformed input',peak)
    return peak,[buf[j:j+20] for j in range(0,len(buf),20)]


def generated(word,draws,beta,undo):
    rows=[]
    q=[]
    for x,u in zip(word,draws,strict=True):
        d=2*(x%2)-1
        z=sum(q)+sum(q[:1])
        accepted=u<10+d*z
        rows.append(x+32*accepted)
        if accepted:
            q=[d*beta[x//2]]+q[:2]
        elif undo:
            q=q[1:]
    return rows


def fixture(r):
    sign=2*r.randrange(2)-1
    beta=[0,2*sign]+[sign*r.choice(CHOICES) for _ in range(12)]
    opening=[[1]*12,[0]*12]
    words=[opening+[[r.randrange(28) for _ in range(12)] for _ in range(30)],
           opening+[[2*(j%13+1)+1]*12 for j in range(30)]]
    noise=[[r.randrange(20) for _ in range(12)] for _ in range(32)]
    goal=[r.randrange(28) for _ in range(24)]
    fresh=[r.randrange(20) for _ in goal]
    for undo in (False,True):
        y=generated(goal,fresh,beta,undo)
        for block in (False,True):
            paid=sum([generated(x,u,beta,undo) for x,u in zip(words[block],noise)],[])
            yield undo,block,beta,paid,y


def interval(m,rows,minimum):
    # Two-sided empirical Bernstein with a union bound across 28 means.
    n=len(rows)
    variance=fsum((v-m)**2 for v in rows)/(n-1)
    width=sqrt(2*variance*log(2240)/n)+7*(1-minimum)*log(2240)/(3*(n-1))
    return [max(minimum,m-width),min(1,m+width)]


def measure(lib,n=16384):
    seed=7096512485
    r=Random(seed)
    allrows={}
    width=0
    for _ in range(n):
        for undo,block,beta,paid,goal in fixture(r):
            peak,cells=evaluate(lib,undo,block,beta,paid,goal)
            width=max(width,peak)
            for j,cap in enumerate((16,32)):
                key=('Repeat' if block else 'Uniform')+('_Undo_' if undo else '_Hold_')+str(cap)
                scores=cells[24*j:24*(j+1)]
                data=allrows.setdefault(key,dict(quality=[],exact=[],last_six=[]))
                data['quality'].append(1-fsum(z[0] for z in scores)/24)
                data['exact'].append(fsum(z[1] for z in scores)/24)
                data['last_six'].append(1-fsum(z[0] for z in scores[-6:])/6)
                if block:
                    data.setdefault('online_gain',[]).append(fsum(z[2] for z in scores)/24)
    values={}
    for key,table in allrows.items():
        data=values[key]={}
        for k,rows in table.items():
            m=fsum(rows)/n
            minimum=.5 if k in ('quality','last_six') else 0.
            data[k]=dict(mean=m,simultaneous95=interval(m,rows,minimum))
    return dict(seed=seed,histories=n,goals_per_layout=1,max_live_types=width,
                posterior_cells=n*4*48,values=values)


if __name__=='__main__':
    print(json.dumps(measure(library(sys.argv[1])),sort_keys=True,separators=(',',':')))
