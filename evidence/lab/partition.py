"""Final G1 development screen. Fit features on actual downstream gains."""
import sys,json
from itertools import combinations
from dataclasses import asdict
from collections import defaultdict
from copy import deepcopy
import numpy as np
from .schema import require,Decision
from .rollout import Agent
from .reader import Reader
from .panel import archive,boards,weights
from .deploy import Challenge
from .oracle import support
from .cost import Meter
from .judge import grade
from .baselines import association,scripts,suite,Control
from .worlds.bench import READ,STOP,press
from .separate import Buyer
from .attain import Adaptive,OptimalBlind
from .decide import source,report,BLIND

ORIGINS=(840000000,850000000)
GROUPS=('addressed','moved','stable','all')
FIELDS=[g+'_'+k for g in GROUPS for k in ('count','max','min','avg')]
PAIRS=list(combinations(range(len(FIELDS)),2))
NAMES=FIELDS+[op+'('+FIELDS[i]+','+FIELDS[j]+')' for op in ('min','max') for i,j in PAIRS]


def stats(first,v,addr):
    # Same input vocabulary for both regressions, no label at the new setting.
    old=dict(first.items)
    values=association(first)
    groups=[[] for _ in GROUPS]
    for j,z in v.items:
        if z[0]==0:
            x=float(values[j])
            if j==addr:
                groups[0].append(x)
            groups[1 if z[-1]!=old[j][-1] else 2].append(x)
            groups[3].append(x)
    out=[]
    for g in groups:
        out.extend([len(g),max(g,default=0.),min(g,default=0.),sum(g)/max(1,len(g))])
    return out


def stump(rows,y):
    x=np.array(rows,float)
    y=np.array(y,float)
    best=(-1.,0,0.,0.,0.)
    scanned=0
    for k in range(x.shape[1]+2*len(list(combinations(range(x.shape[1]),2)))):
        if k<x.shape[1]:
            z=x[:,k]
        else:
            pairs=PAIRS if x.shape[1]==len(FIELDS) else list(combinations(range(x.shape[1]),2))
            op,n=divmod(k-x.shape[1],len(pairs))
            i,j=pairs[n]
            z=(np.maximum if op else np.minimum)(x[:,i],x[:,j])
        for threshold in np.unique(z)[1:]:
            scanned+=1
            mask=z>=threshold
            left,right=y[~mask],y[mask]
            lo,hi=float(left.mean()),float(right.mean())
            gain=len(left)*len(right)*(hi-lo)**2/len(y)
            if gain>best[0]+1e-10:
                best=(gain,k,float(threshold),lo,hi)
    require(scanned>0)
    gain,k,t,lo,hi=best
    return dict(index=k,feature=NAMES[k],threshold=t,low=lo,high=hi,scanned=scanned)


def winner(tree,values):
    k=tree['index']
    if k<len(values):
        z=values[k]
    else:
        pairs=PAIRS if len(values)==len(FIELDS) else list(combinations(range(len(values)),2))
        op,n=divmod(k-len(values),len(pairs))
        i,j=pairs[n]
        z=(max if op else min)(values[i],values[j])
    return tree['high'] if z>=tree['threshold'] else tree['low']


class Policy(Agent):
    def __init__(self,w,trees):
        super().__init__(w)
        self.trees=trees

    def begin(self,v):
        super().begin(v)
        self.start=v
        self.used=set()

    def choose(self,v):
        d,p=super().choose(v)
        fees=dict(zip(v.legal,v.prices))
        scores={STOP:0.}
        if READ not in self.used:
            for a in v.legal:
                if a==READ:
                    z=stats(self.start,v,None)
                elif a[0]==0 and a not in self.used and v.remaining>=2:
                    z=stats(self.start,v,a[1][0])
                else:
                    continue
                cost=fees[a]+(fees[READ] if a!=READ else 0)
                scores[a]=winner(self.trees[int(a==READ)],z)-cost/1000
        cmd=max(scores,key=lambda a:(scores[a],a==STOP,p[v.legal.index(a)]))
        self.last=np.eye(9,dtype=np.float32)[[v.legal.index(cmd)]]
        return Decision(cmd,d.forecasts),[float(x==cmd) for x in v.legal]

    def update(self,row):
        super().update(row)
        self.used.add(row.decision.command)


def extra(seed,m,n=256):
    for pair,side in boards(712000000+seed*1000,n):
        for path in [(),*combinations(range(6),2)]:
            host=Challenge(pair[side],support(pair),len(path)+1)
            v=start=host.reset()
            for j in path:
                v,_=host.step(press(j))
            results=[]
            for a in (STOP,READ):
                b=deepcopy(host)
                post,_=b.step(a)
                r=Reader()
                r.begin(start)
                r.extend(post,slice(-1,None))
                table=r.export(post)
                b.commit(table)
                results.append(table)
            cases=b.cases()
            m.add('training',steps=len(path)+2,readings=1,fees=5*len(path)+30,fits=2,calls=2)
            yield start,v,path,grade(results[1],cases)-grade(results[0],cases)


class Double(Control):
    def begin(self,v):
        Reader.begin(self,v)
        self.t=0
        self.tried=set()
        x=association(v)
        price=dict(zip(v.legal,v.prices))
        options=[(0,())]
        for js in [(),*((j,) for j in range(6)),*combinations(range(6),2)]:
            key=tuple(sorted(x[j] for j in js))
            closest=min(self.bank[len(js)],key=lambda q:sum((a-b)**2 for a,b in zip(q,key)))
            value=self.bank[len(js)][closest]
            options.append((value-(price[READ]+len(js)*price[press(0)])/1000,js+(6,)))
        self.plan=[v.legal[i] for i in max(options)[1]]


def prepare(folder,seed,m):
    w=weights(folder,seed)
    a=archive(seed,512,m)
    bank=scripts([(association(a[i][0]),[t[5]-t[4] for t in a[i:i+6]]) for i in range(0,len(a),6)])
    batch=[[],[]]
    lookup=[defaultdict(list) for _ in range(3)]
    for v,j,post,_,before,after in a:
        batch[0].append((stats(v,v,j),after-before))
        batch[1].append((stats(v,post,None),after-before))
        lookup[1][(association(v)[j],)].append(after-before)
    for v,z,path,y in extra(seed,m):
        batch[1].append((stats(v,z,None),y))
        x=association(v)
        lookup[len(path)][tuple(sorted(x[j] for j in path))].append(y)
    db=[{k:float(np.mean(y)) for k,y in d.items()} for d in lookup]
    rng=np.random.default_rng([seed,991])
    def fit(shuffle):
        trees=[]
        for rows in batch:
            x,y=zip(*rows)
            tree=stump(x,rng.permutation(y) if shuffle else y)
            m.add('training',proposals=tree['scanned'],rejected=tree['scanned']-1,updates=1)
            trees.append(tree)
        return trees
    real,shuffled=fit(False),fit(True)
    controls=suite(bank,None,m,seed)
    m.add('training',updates=2)
    refs=dict(exact=OptimalBlind(0.),adaptive=Adaptive(),**{k:controls[k] for k in BLIND[1:]},
              double=Double('double',db,None,m,seed),shuffled=Policy(w,shuffled),
              priority=Buyer(w,{(True,False):0.,(True,True):.5,(False,False):.1,(False,True):.3}))
    return Policy(w,real),refs,real,shuffled


def evaluate(folder,seed):
    m=Meter()
    a,refs,real,shuffled=prepare(folder,seed,m)
    m.tick('training')
    for origin in ORIGINS:
        work=Meter()
        rows=[source(seed,i,a,refs,work,origin) for i in range(48)]
        work.tick('verification')
        yield dict(seed=seed,origin=origin,practice=asdict(m.bill()),evaluation=asdict(work.bill()),
                   trees=real,shuffled=shuffled,rows=rows)


if __name__=='__main__':
    if len(sys.argv)==2:
        with open(sys.argv[1]) as f:
            data=list(map(json.loads,f))
        origin=data[0]['origin']
        require(origin in ORIGINS and all(r['origin']==origin for r in data))
        print(json.dumps(report(data,origin,('shuffled','priority'),48,BLIND+('double',)),indent=2))
    else:
        for r in evaluate(sys.argv[1],int(sys.argv[2])):
            print(json.dumps(r,separators=(',',':')),flush=True)
