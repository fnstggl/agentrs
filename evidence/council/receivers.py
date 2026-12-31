"""Examiner and two donor-independent buyers, with public slot rebinding."""
from random import Random
import sys
from .records import measure,archive,require,canonical,digest
from .interface import OPEN,history,prices
from .host import goals,meter,rates,world
from .rival import buy_report

FIRST = 376500


def binding(r):
    rng = Random(r)
    while True:
        physical = [0]+rng.sample(range(1,25),24)
        if all(i!=physical[i] for i in range(1,25)):
            return physical


def hardware(r,k):
    appeal,ranks,f,m,sign = world(r-1000,k)
    p = binding(r)
    new = [[v[p.index(i)] for i in range(25)] for v in ranks]
    change = {3:8,8:15,15:3}
    return bool(appeal^(k in ('Leader','Appeal'))),new,change[f],change[m],1-sign


def buy(r,k,policy):
    p = binding(r)
    ask = meter(hardware(r,k),r+100000,6)
    def run():
        x,y,probes = [],[],[]
        fixed = Random(383615)
        for i in range(6):
            info = {}
            if i<2:
                w = list(OPEN[i])
            elif policy=='fixed':
                w = [1,0,2,0,1,0,2,0,1] if i==2 else fixed.sample(range(1,25),9)
            else:
                v,info = buy_report([[p.index(t) for t in line] for line in x],y)
                w = [p[t] for t in v]
            probes.append(dict(before=digest(canonical([x,y,w,info])),work=info))
            y.append(ask(w))
            x.append(w)
        return x,y,probes
    (x,y,probes),cost = measure(run)
    history(x,y,6)
    return dict(g=r,k=k,p=p,x=x,y=y,prices=prices(6),sha=digest(canonical([p,x,y])),
                probes=probes,cost=cost)


def hold(r,k):
    def generate():
        x = goals(r)
        env = hardware(r,k)
        return x,[rates(env,w) for w in x]
    (x,p),cost = measure(generate)
    return dict(g=r,k=k,x=x,p=p,cost=cost)


if __name__=='__main__':
    name = sys.argv[1]
    require(name in ['fixed','active','goals'],'recipient')
    archive('rec-'+name,hold if name=='goals' else lambda g,k:buy(g,k,name),first=FIRST)
