"""Scoped per-graph transformations of the D01 intermediate representation."""
from collections import defaultdict
import json
import numpy as np
from edits import INT, change, fitted
from challenge import Challenger
from lab.graph import Program

def sites(p):
    consumers=defaultdict(list)
    for i,row in enumerate(p.ops):
        for port in INT[row[0]]:
            j=row[port]
            if p.ops[j][0]!='constant':
                consumers[j].append((i,port))
    for src,arcs in consumers.items():
        if len(arcs)>1:
            yield src,tuple(arcs)
        for a in arcs:
            yield src,(a,)

def splice(p,site):
    src,arcs=site
    if not arcs or any(p.ops[i][port]!=src for i,port in arcs):
        raise ValueError('bad site')
    # change() inserts the read at zero and appends the write.
    i,port=arcs[0]
    q=json.loads(change(p,('delay',i,port,src)).dump())
    for i,port in arcs[1:]:
        q['nodes'][1+i][port]=0
    return Program(q)

def bypass(q,ports):
    obj=json.loads(q.dump())
    write=next(a for a in q.ops if a[0]=='write' and a[1]==q.ops[0][1])
    for i,port in ports:
        if obj['nodes'][i+1][port]!=0:raise ValueError('not the new read')
        obj['nodes'][i+1][port]=write[2]
    return Program(obj)

def feature(p,site,tape):
    # One-frame sensitivity at the incumbent. The hypothesized state
    # transition is never executed here. Parent signals are binary except
    # for the raw input. Probe the port by sending the opposite bit.
    src,arcs=site
    row=p.ops[src]
    if row[0]=='input':
        flip=[int(w[-2]) for w,_ in tape]
    else:
        obj=json.loads(p.dump())
        obj['out']=src
        tap=Program(obj)
        flip=[1-tap.run(w)[-1] for w,_ in tape]
    pred=np.asarray([p.run(w)[-1] for w,_ in tape])
    labels=np.asarray([y for _,y in tape])
    if np.sum(pred!=labels)>len(tape)/2:labels=1-labels
    change_at=[]
    # Controlled substitution of a constant into the original data flow.
    for value in set(flip):
        obj=json.loads(p.dump())
        obj['nodes'][src]=['constant',value]
        fake=Program(obj)
        change_at.extend((k,fake.run(w)[-1]) for k,(w,_) in enumerate(tape) if flip[k]==value)
    effect=np.array([v for k,v in sorted(change_at)])!=pred
    err=pred!=labels
    # Whole-source intervention. It overstates the effect for some
    # single ports. Include how many consumers are actually rerouted.
    count=sum(r[pos]==src for r in p.ops for pos in INT[r[0]])
    return [1.,float(row[0]=='input'),float(row[0]=='gather'),
            float(row[0]=='select'),len(arcs)/count,len(arcs),count,
            src/len(p.ops),min(i for i,j in arcs)/len(p.ops),
            np.std(flip),effect.mean(),(effect & err).mean(),err.mean(),
            (effect & ~err).mean(),effect.mean()*len(arcs)/count]

def features(p,S,tape):
    by={}
    out=[]
    for src,arcs in S:
        if src not in by:by[src]=feature(p,(src,arcs),tape)
        f=by[src].copy()
        f[4],f[5],f[8]=len(arcs)/f[6],len(arcs),min(i for i,j in arcs)/len(p.ops)
        f[-1]=f[10]*f[4]
        out.append(f)
    return np.array(out)

def scores(p,S,tape,method,rng):
    if method=='random':return rng.random(len(S))
    if method=='degree':return np.array([len(a) for s,a in S])
    if method=='all':return np.zeros(len(S))
    X=features(p,S,tape)
    if method=='influence':return X[:,-1]
    return X@np.array(method)

class Joint(Challenger):
    """Each attempted placement is billed. Only the original graph is
    revised here. Retain every admitted alternative through acquisition."""
    def __init__(self,p,pool,method,cap,seed=0):
        super().__init__([p],pool,attempts=cap,purchases=8)
        self.method=method
        self.rng=np.random.default_rng(seed)
        self.contexts=[]
    def expand(self,limit):
        p=self.programs[0]
        S=[e for e in sites(p) if e not in self.tried]
        if not S:return
        tape=[(self.pool[i],y) for i,y in zip(self.t,self.y)]
        value=scores(p,S,tape,self.method,self.rng)
        order=np.argsort(-value,kind='stable')[:min(limit,self.attempts-len(self.bills))]
        self.contexts.append((len(tape),len(S),value.tolist(),order.tolist()))
        for j in order:
            site=S[j]
            self.tried.add(site)
            start=self.transitions
            try:out=self._add(splice(p,site),site)
            except ValueError:out='invalid edit'
            self.bills.append((site,out,self.transitions-start))
