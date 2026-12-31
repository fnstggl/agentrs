"""Paired simulation with new words. No study streams or solver imports."""
import ctypes as C
from math import fsum,log
from pathlib import Path
from random import Random
import sys
import json


def library(path):
    lib=C.CDLL(str(Path(path).resolve()))
    ptr=C.POINTER(C.c_uint8)
    lib.assess.argtypes=[C.c_int,ptr,C.c_int,ptr,C.POINTER(C.c_double)]
    lib.assess.restype=C.c_int
    return lib


def generate(order,tokens,coins,mode):
    previous={}
    log=[]
    for token,r in zip(tokens,coins,strict=True):
        site=token//2
        i=order.index(site)
        a=previous.get(order[i-1],(-1,0))
        b=previous.get(order[(i+1)%10],(-1,0))
        z=a[1]*b[1] if mode else max(a,b)[1]
        y=1 if r<2+(2*(token%2)-1)*z else -1
        previous[site]=(len(log),y)
        log.append(token+32*(y>0))
    return log


def draws(r):
    order=r.sample(range(10),10)
    x=[[1]*12,[3]*12]+[[r.randrange(20) for j in range(12)] for _ in range(30)]
    x.append([r.randrange(20) for j in range(24)])
    coins=[[r.randrange(4) for _ in w] for w in x]
    for mode in (0,1):
        words=[generate(order,a,b,mode) for a,b in zip(x,coins)]
        yield mode,sum(words[:-1],[]),words[-1]


def posterior(lib,mode,buy,goal,n):
    if len(buy)!=384 or len(goal)!=24 or n not in (16,32):
        raise ValueError('shape')
    raw=(C.c_double*98)()
    if lib.assess(mode,(C.c_uint8*384)(*buy),n,(C.c_uint8*24)(*goal),raw):
        raise ValueError('native')
    return list(raw)


def choose(m):
    return int(m>.5)-int(m<-.5)


METRICS=('exact','concentration','paid_continuous','online_continuous',
         'paid_ternary','online_ternary','continuous_gain','ternary_gain',
         'action_change','last_six_gain')


def row(raw):
    cont=tri=add=benefit=changed=late=0
    for t in range(24):
        m0,second0,m,v=raw[2+4*t:6+4*t]
        u0,u=choose(m0),choose(m)
        if min(v-m*m,second0-m0*m0)<-1e-10:
            raise ValueError('second moment')
        cont+=1-(v-m*m)/4
        tri+=1-(v+u*u-2*u*m)/4
        add+=(m0-m)**2/4
        b=((u0-m)**2-(u-m)**2)/4
        if b < -1e-12:
            raise ValueError('action')
        benefit+=b
        changed+=u0!=u
        if t>=18:
            late+=b
    return (raw[0],raw[1],(cont-add)/24,cont/24,(tri-benefit)/24,tri/24,
            add/24,benefit/24,changed/24,late/6)


def interval(m,n):
    # Two tails for each of 40 means. Invert the bounded-observation
    # Chernoff inequality, not a binomial sampling model of the goals.
    def kl(u):
        return ((m*log(m/u) if m>0 else 0)+
                ((1-m)*log((1-m)/(1-u)) if m<1 else 0))
    def end(q):
        p=m
        for _ in range(48):
            z=(p+q)/2
            if z<=0 or z>=1 or n*kl(z)>log(1600):
                q=z
            else:
                p=z
        return q
    return end(0),end(1)


def study(lib,n=1024):
    seed=17713538671
    r=Random(seed)
    groups={}
    for _ in range(n):
        for mode,buy,goal in draws(r):
            for cap in (16,32):
                tag=('Agreement' if mode else 'Recent')+'_'+str(cap)
                q=row(posterior(lib,mode,buy,goal,cap))
                if not all(-1e-10<=x<=1+1e-10 for x in q):
                    raise ArithmeticError('score')
                groups.setdefault(tag,[]).append(q)
    data={}
    for tag,entries in groups.items():
        out=data[tag]={}
        for k,col in zip(METRICS,zip(*entries),strict=True):
            m=fsum(col)/n
            out[k]=dict(mean=m,simultaneous95=interval(m,n))
    return dict(seed=seed,histories=n,goals_per_history=1,
                posterior_calls=n*4,all_ring_forecast_terms=4*24*181440*n,values=data)


if __name__=='__main__':
    print(json.dumps(study(library(sys.argv[1])),sort_keys=True,separators=(',',':')))
