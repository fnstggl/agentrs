"""Common machinery for the allotment recipient and service checks."""
from itertools import product,groupby
from pathlib import Path
import json

import numpy as np
import torch

from lab.allot_rule import emit
from allot.review import check_orders as records, normal_inputs, normal_replay, ep_replay

check,sha,plain=records.check,records.sha,records.canonical
RULES=normal_inputs.RULES
MEANING=('Flexible','Queue')


def load(root,cache=None):
    ep_replay.configure()
    expected=json.loads((root/'review'/'ep_replay.json').read_bytes())
    prior=next(v for v in expected['runs'] if v['arm']=='trained' and v['n']==10000)
    if cache is not None:
        state=torch.load(cache/'ep'/'trained-10000-6.pt',map_location='cpu',weights_only=True)
        p=state['net']
    else:
        _,a=ep_replay.arrays_at(root,None)
        rows=normal_replay.prepare([x[:9000] for x in a])
        p=ep_replay.initial()
        opt=[(torch.zeros_like(t),torch.zeros_like(t)) for t in p.values() if t.requires_grad]
        for i in range(1,7):
            ix=torch.randperm(9000,generator=torch.Generator().manual_seed(8171+i))
            for j,ids in enumerate(ix.split(90)):
                ep_replay.update(p,opt,tuple(x[ids] for x in rows),100*(i-1)+j+1)
    check(ep_replay.exact(p.values())==prior['epochs'][-1]['weights'],'learned state')
    return p


def source(x,y):
    # On all these trajectories a single repeated side and at most three
    # distinct opposite-side runs suffice. No sampling approximation is needed.
    check(x[:2]==records.OPEN and len(x)==len(y),'opening')
    signs=np.array(y)*(1 if y[0]>=0 else -1)
    offset,scale,_,=normal_inputs.rates(signs[None])
    ids=[]; potentials=[]; totals=np.zeros(2)
    for (a,b),u in zip(x[1:],signs[1:],strict=True):
        check(len(a)==len(b) and min(len(set(a)),len(set(b)))==1,'repeat')
        seq=[(255-i+256*j,len(list(l))) for (i,j),l in groupby(zip(a,b))]
        index,lengths=zip(*seq)
        check(len(set(index))==len(index) and sorted(lengths) in [[1],[1,2,3]],'multiplicity')
        ids.append(index+(index[-1],)*(3-len(index)))
        table=normal_inputs.table(len(set(b))==1,lengths)
        e=(u-offset[0]-scale[0]*table)/.28
        lik=np.exp(np.maximum(-.5*e*e,-48.))
        totals+=np.log(lik.mean(axis=1))
        potentials.append(lik/lik.sum(axis=1,keepdims=True))
    idx=int(totals[1]>totals[0])
    z=normal_replay.decode(np.asarray(ids)[None])
    p=torch.tensor(np.stack(potentials)[:,idx],dtype=torch.float32)[None]
    return RULES[idx],z,p


def integer(mu):
    return np.rint(mu*60/max(1.e-8,np.max(abs(mu)))).astype(int).reshape(2,8).tolist()


@torch.no_grad()
def infer(net,features,steps,adjust=True,warm=None):
    rule,z,p=features
    old=None
    if warm is not None:
        old=torch.from_numpy(np.frombuffer(warm,dtype='<f8').copy().reshape(2,1,-1))
    mu,_,sites=ep_replay.regress(net,z,p,steps,adjust,old)
    return integer(mu[-1,0].numpy()),b''.join(t.numpy().astype('<f8').tobytes() for t in sites)


def selected(rule,v):
    return dict(kind='induced',v=v,rule=rule,edit='none')


def raw(model):
    if model['kind']=='induced':
        check(model['rule'] in RULES and model['edit']=='none','catalog')
        return emit(model['rule'],model['v']).dump().encode()
    check(model['kind'] in records.LAWS[:3],'control')
    return records.build(model['kind'],model['v']).dump().encode()


class Machine:
    def __init__(self,words):
        self.seen={}
        self.words=words

    def evaluate(self,m):
        key=plain(m)
        if key not in self.seen:
            value=raw(m)
            actual,meter=records.execute(value,self.words)
            kind=m['kind']
            if kind=='induced':
                kind=MEANING[RULES.index(m['rule'])]
            ref=records.count(kind,m['v'],self.words)
            check(actual==ref and meter['bytes']==len(value),'D01 and direct law')
            self.seen[key]=(sha(value),len(value),actual)
        return self.seen[key]


def calibration(a,y):
    x=np.ascontiguousarray(a,dtype=float)
    z=np.asarray(y,dtype=float)
    t=x-x.mean()
    rate=(t@(z-z.mean())+(.25 if z[0]>=0 else -.25))/(t@t+.1)
    h=[float(z.mean()-rate*x.mean()),float(rate)]
    exact=records.refit(a,y)
    check(all(abs(a-float(b))<1.e-10 for a,b in zip(h,exact,strict=True)),'exact rational calibration')
    return h


def grade(h,seq,y,target):
    n=len(y)
    head=calibration(seq[:n],y)
    pred=head[0]+head[1]*np.asarray(seq[n:],np.int64)
    err=np.abs(pred-target)
    check(len(err)==128 and min(abs(err-.9))>1.e-10,'endpoint margin')
    return dict(sha=h,counts=seq,pred=pred.tolist(),head=head,absolute=float(err.sum()),
                hits=int((err<=.9).sum()))


def times(costs):
    return dict(**records.clocks(costs),wall=round(sum(c['wall'] for c in costs),8),
                calls=len(costs))
