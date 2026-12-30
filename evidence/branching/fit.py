"""Practice only. None of the two target datasets are imported here."""
from time import process_time_ns
from collections import Counter,defaultdict
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from grammar import original,embed,export,apply,head,splice
from induction import Search
from lab.policy import Margins,investigate,STOP
from lab.schema import Goal,View
from itertools import product

ALL=tuple(product(range(6),range(6),range(2)))

def task(seed):
    rng=np.random.default_rng(seed+9401)
    d=int(rng.integers(4,14))
    y=rng.integers(3,size=136)
    z=rng.standard_normal((3,3))*rng.uniform(.4,2.)
    w=rng.standard_normal((3,d))
    w[:,rng.random(d)<.25]=0.
    a=(z[y]+rng.standard_normal((len(y),3))*.5)@w+rng.standard_normal((len(y),d))
    for j in range(d):
        if rng.random()<.25:
            a[:,j]=np.abs(a[:,j]-rng.normal())
    q=(a-a[:72].mean(0))/a[:72].std(0)
    return np.clip((q*5+15).round(),0,30).astype(int),y

def measured(x,y,c,idx,later=4):
    z=embed(c,x)
    graph=export(c,z,idx,y[idx],x.shape[1])
    part=apply(graph,x)
    fit=np.concatenate((idx,np.arange(68,68+later)))
    f=head(part,fit,y[fit])
    return float(np.mean(f[part[72:]]==y[72:]))

def train_editor():
    rows=[]
    stats=defaultdict(list)
    bill=Counter()
    for i in range(144):
        x,y=task(i)
        idx=np.arange((8,10,12,14,16,24,32)[i%7])
        s=Search(x[:72],72+i,mode='plain',motifs=ALL)
        for _ in range(3):
            cache,trials=s.generation(idx,y[idx],16)
            values={c:measured(x,y,c,idx) for c in cache}
            for c,(obs,pred,slot) in cache.items():
                rows.append((obs,values[c]))
            for a,b in trials:
                gain=values[b]-values[a]
                bill['better' if gain>0 else 'equal' if gain==0 else 'worse']+=1
                if len(b.terms)==len(a.terms)+2:
                    first,last=b.terms[-2:]
                    stats[(first[0],last[0],int(last[1]==x.shape[1]+len(b.terms)-2))].append(gain)
            s.live=sorted(cache,key=values.get,reverse=True)[:5]
        bill.update(s.cost)
    model=ExtraTreesRegressor(n_estimators=32,max_depth=10,min_samples_leaf=16,random_state=44,n_jobs=1)
    model.fit(*zip(*rows))
    keep=sorted(stats,key=lambda k:sum(stats[k])/(20+len(stats[k])),reverse=True)[:6]
    return model,tuple(keep),dict(bill=bill,rows=len(rows),selected=keep,raw=sorted(stats.items()))

def descriptors(pred,x,idx,j):
    dist=((x[j]-x)**2).sum(1)
    a=np.argmin(dist[idx])
    modal=np.bincount(pred[:,j],minlength=3).argmax()
    return [min(4,int(dist[idx[a]]/(x.shape[1]*12))),
            min(4,int(np.mean(np.sort(dist)[:6])/(x.shape[1]*7))),
            int(np.mean(pred[:,idx[a]]==modal)>.5),
            int(np.mean(pred[:,j]==modal)*4),
            min(4,int(np.mean(pred==modal)*6))]
def encode(v,blind):
    a,b,c,d,e=v
    return (('bias',),('far',a),('density',b),('both',a,b),('boundary',0 if blind else c),
            ('dissent',0 if blind else d),('size',0 if blind else e),('cross',a,0 if blind else d))

def train_buyer(model,motifs):
    forced=[]
    bill=Counter()
    for i in range(64):
        x,y=task(200+i)
        idx=np.arange(8+i%8)
        s=Search(x[:72],152+i,model,motifs=motifs)
        for j in range(3):pred=s.advance(idx,y[idx],16)
        before=measured(x,y,s.live[0],idx,0)
        candidates=np.random.default_rng(i).choice(np.arange(len(idx),68),size=10,replace=False)
        # Force alternatives from an identical search state, including RNG.
        import copy
        for t in candidates:
            f=copy.deepcopy(s,{id(model):model})
            nxt=np.append(idx,t)
            f.advance(nxt,y[nxt],16)
            gain=measured(x,y,f.live[0],nxt,0)-before
            forced.append([descriptors(pred,x[:72],idx,int(t)),gain])
            bill.update({k:f.cost[k]-s.cost[k] for k in f.cost})
        bill.update(s.cost)
    buyers=[Margins().fit([(encode(v,b),gain) for v,gain in forced]) for b in (False,True)]
    return buyers,dict(bill=bill,forced=forced)

def decide(est,pred,x,idx,blind,price=1):
    opts=sorted(set(range(len(x)))-set(idx))
    state={j:descriptors(pred,x,idx,j) for j in opts}
    cmd=tuple((2,(j,)) for j in opts)+(STOP,)
    v=View(tuple((j,tuple(state[j])) for j in opts),Goal(opts[0],0),cmd,(price,)*len(opts)+(0,),16-len(idx))
    scores=investigate(est,state,v,lambda rows,v,a:encode(rows[a[1][0]],blind))
    best=max(scores,key=lambda a:(scores[a],a==STOP))
    return None if best==STOP else best[1][0],list(scores.values())

def fit():
    start=process_time_ns()
    model,motifs,editor=train_editor()
    mid=process_time_ns()
    buyers,acq=train_buyer(model,motifs)
    return model,motifs,buyers,dict(editor=editor,buyer=acq,ns=[mid-start,process_time_ns()-mid])
if __name__=='__main__':
    m,t,b,log=fit()
    print(json.dumps(log,separators=(',',':')))
