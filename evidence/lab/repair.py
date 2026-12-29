"""C11 diagnostic. See repair_plan.md. Same readout and decision operator."""
from dataclasses import replace,asdict
import json
import numpy as np
from .panel import archive,Rolling,boards,fast,weights
from .attain import Adaptive,OptimalBlind
from .policy import Margins,features
from .worlds.bench import STOP,READ,press
from .reader import Reader
from .deploy import Challenge,matched
from .run import episode
from .cost import Meter
from .schema import require
from .oracle import support
from .judge import grade
ARMS=('old','veto','expanded','relative','relative_old','blind','analytic')


def canonical(x,anchor=False):
    out=[x[0]]
    for op,t,addr,kind,hist,u,z in x[1:]:
        # Discard the names of values. Keep the multiplicities of joint
        # observations and the indicator of change for each item.
        out.append((op,t,addr,kind,tuple(sorted(n for _,n in hist)),False if anchor else u!=z))
    return tuple(sorted(out))


class Transform:
    def __init__(self,est,mode):
        self.est=est
        self.mode=mode

    def value(self,x):
        if self.mode=='veto' and x[0][0]==READ[0] and all(q[-2]==q[-1] for q in x[1:]):
            return -1.
        if self.mode.startswith('relative'):
            x=canonical(x,anchor=self.mode=='relative' and x[0][0]==0)
        return self.est.value(x)


def extra(seed,n,m):
    rows=[]
    for pair,k in boards(seed,n):
        results=[]
        for cmd in (READ,STOP):
            b=Challenge(pair[k],support(pair),1)
            first=b.reset()
            v,_=b.step(cmd)
            r=Reader()
            r.begin(first)
            r.extend(v,slice(-1,None))
            table=r.export(v)
            b.commit(table)
            results.append(grade(table,b.cases()))
        rows.append((features(first,first,READ),results[0]-results[1]))
    m.add('training',fits=n*2,calls=n*2,steps=2*n,readings=n,fees=n*30)
    return rows


def train(w,seed,m,n=512,archive_out=None):
    base=620000000+seed*10000
    rows=archive(base,n,m)
    if archive_out is not None:
        archive_out.extend(rows)
    x=[]
    for start,j,post,last,q0,q1 in rows:
        x.append((features(start,start,press(j)),q1-q0))
        x.append((features(start,post,READ),q1-q0))
    added=extra(base,n,m)
    more=x+added
    cv=lambda data:[(canonical(x),y) for x,y in data]
    plain=Margins().fit(x)
    versions=[plain,plain,Margins().fit(more),Margins().fit(cv(more)),Margins().fit(cv(x))]
    m.add('training',updates=4)
    out={name:Rolling(w,Transform(est,name)) for name,est in zip(ARMS,versions)}
    # Extra ablations isolate changing the press context from symmetry.
    out['relative_only']=Rolling(w,Transform(versions[3],'relative_only'))
    out['anchored_old']=Rolling(w,Transform(versions[4],'relative'))
    return dict(**out,blind=OptimalBlind(),analytic=Adaptive()),sum(v!=0. for _,v in added)


def assess(folder,seed):
    m=Meter()
    arms,nonzero=train(weights(folder,seed),seed,m)
    m.tick('training')
    rows=[]
    for i,(pair,which) in enumerate(boards(750000000+seed*1000,16)):
        panel={a:episode(Challenge(pair[which],support(pair),4),p,m,scorer=fast) for a,p in arms.items()}
        results={}
        for (a,r),score in zip(panel.items(),matched(list(panel.values()))):
            seq=''.join(str(z['pre']['legal'].index(z['decision']['command']))
                        for z in (json.loads(s)['payload'] for s in r['steps']))
            results[a]=[score,r['cost'],seq]
        rows.append(results)
    return dict(seed=seed,nonzero=nonzero,bill=asdict(m.bill()),rows=rows)


def summary(records):
    require([r['seed'] for r in records]==list(range(101,109)))
    boot=np.random.default_rng(125).integers(8,size=(20000,8))
    per={}
    for name in records[0]['rows'][0]:
        per[name]=np.array([[[z[0],z[0]-z[1]/1000,z[2].startswith('6')] for z in
                             (t[name] for t in r['rows'])] for r in records])
    diffs={}
    for a,b in [('expanded','old'),('veto','old'),('expanded','veto'),('relative','expanded'),
                ('relative_only','expanded'),('relative','relative_only'),('relative','anchored_old'),
                ('relative','blind'),('relative','analytic'),('expanded','blind'),('expanded','analytic')]:
        d=(per[a]-per[b])[:,:,1].mean(1)
        diffs[a+' vs '+b]=[float(d.mean()),*np.quantile(d[boot].mean(1),(.025,.975)).tolist()]
    return dict(quality_net_immediate={k:[v.mean((0,1)).tolist(),v[:,::2].mean((0,1)).tolist(),
                   v[:,1::2].mean((0,1)).tolist()] for k,v in per.items()},net_deltas=diffs)


if __name__=='__main__':
    import sys
    if len(sys.argv)==2:
        print(json.dumps(summary(list(map(json.loads,open(sys.argv[1])))),indent=2))
    else:
        for seed in range(int(sys.argv[2]),int(sys.argv[3])):
            print(json.dumps(assess(sys.argv[1],seed),separators=(',',':')),flush=True)
