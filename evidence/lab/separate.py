"""G1 revision 1. Calibrate disagreement with realized downstream returns.
All hypotheses are supplied signed projections. No access to host truth.
"""
from collections import defaultdict
from dataclasses import asdict
import sys
import json
import numpy as np
from .worlds.bench import READ,STOP,press
from .rollout import Agent
from .schema import Decision,require
from .decide import source,report,BLIND
from .baselines import scripts,suite,association
from .attain import Adaptive,OptimalBlind
from .cost import Meter
from .panel import weights
from .repair import train

EXTRA=('fixed_split','zero','previous')
ORIGINS=(820000000,830000000)


def support_set(v):
    x=dict(v.items)
    y=x[v.goal.handle][1:-1]
    return tuple((j,b) for j,obs in v.items if obs[0]==0 for b in (0,1)
                 if all(p^b==q for p,q in zip(obs[1:-1],y)))


def split(h,v,a):
    d=dict(v.items)
    return len({d[j][-1]^b^int(j in a[1]) for j,b in h})>1


def fit(rows):
    by=defaultdict(list)
    for is_read,contrast,value in rows:
        by[is_read,contrast].append(value)
    return {key:sum(vals)/len(vals) for key,vals in by.items()}


class Buyer(Agent):
    def __init__(self,w,values):
        super().__init__(w)
        self.values=values

    def begin(self,v):
        super().begin(v)
        self.h=support_set(v)
        self.used=set()
        self.measured=False

    def choose(self,v):
        d,p=super().choose(v)
        fees=dict(zip(v.legal,v.prices))
        scores={STOP:0.}
        if not self.measured and len(self.h)>1:
            for a in v.legal:
                if a!=READ and (a[0]!=0 or a in self.used or v.remaining<2):
                    continue
                charge=fees[a]+(fees[READ] if a!=READ else 0)
                scores[a]=self.values[a==READ,split(self.h,v,a)]-charge/1000
        cmd=max(scores,key=lambda a:(scores[a],a==STOP,p[v.legal.index(a)]))
        self.last=np.eye(9,dtype=np.float32)[[v.legal.index(cmd)]]
        return Decision(cmd,d.forecasts),[float(x==cmd) for x in v.legal]

    def update(self,row):
        super().update(row)
        a=row.decision.command
        self.used.add(a)
        self.measured|=a==READ


def revision(folder,seed):
    m=Meter()
    w=weights(folder,seed)
    archive=[]
    agents,nz=train(w,seed,m,archive_out=archive)
    require(nz==0)
    # Extra unchanged readings from train() all have zero incremental score.
    # At the initial visible setting the compatible predictions always agree.
    data=[(True,False,0.)]*512
    for v,j,post,last,q0,q1 in archive:
        h=support_set(v)
        data.extend([(False,split(h,v,press(j)),q1-q0),(True,split(h,post,READ),q1-q0)])
    values=fit(data)
    bank=scripts([(association(archive[i][0]),[t[5]-t[4] for t in archive[i:i+6]])
                  for i in range(0,len(archive),6)])
    controls=suite(bank,None,m,seed)
    refs=dict(exact=OptimalBlind(0.),adaptive=Adaptive(),**{k:controls[k] for k in BLIND[1:]},
              fixed_split=Buyer(w,{k:.5*int(k[1]) for k in values}),
              zero=Buyer(w,{k:0. for k in values}),previous=agents['expanded'])
    m.add('training',updates=2)
    m.tick('training')
    record=dict(seed=seed,practice=asdict(m.bill()),values={str(k):v for k,v in values.items()})
    a=Buyer(w,values)
    for origin in ORIGINS:
        m=Meter()
        rows=[source(seed,i,a,refs,m,origin) for i in range(16)]
        m.tick('verification')
        yield dict(**record,origin=origin,evaluation=asdict(m.bill()),rows=rows)


if __name__=='__main__':
    if len(sys.argv)==2:
        with open(sys.argv[1]) as f:
            data=list(map(json.loads,f))
        origin=data[0]['origin']
        require(origin in ORIGINS and all(r['origin']==origin for r in data))
        print(json.dumps(report(data,origin,EXTRA),indent=2))
    else:
        for row in revision(sys.argv[1],int(sys.argv[2])):
            print(json.dumps(row,separators=(',',':')),flush=True)
