"""Independent purchase reconstruction and geometric checks for the public schedules."""
from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import (FIRST,OPEN,archive,eligible,execute,goals,lower,machine,profiles,
                             reference,require,scalar,sha,simulate,world)
else:
    from read_world import (FIRST,OPEN,archive,eligible,execute,goals,lower,machine,profiles,
                            reference,require,scalar,sha,simulate,world)


FIXED=('plain','cover','gauge')
PRICES=dict(moves=256,resets=32,placements=192,reads=32,fields=576,replies=192,extra_moves=0)


def layout():
    first=[]
    for part in range(10,120,10):
        first.append([part+8,4,part,4,part+8,6])
    tests=[(1,1)]+[pair for i in range(9,12) for pair in ((1,i),(i,1))]
    for j,(incoming,outgoing) in enumerate(tests,start=2):
        first.append([10,10*j+4,18,8,incoming*10+4,outgoing*10])
    return first


def schedule(name,g):
    seed=[126508,FIXED.index(name),g-FIRST]
    rng=np.random.default_rng(seed)
    x=OPEN+(layout() if name=='gauge' else [])
    for j in range(len(x),32):
        if name=='plain':
            order=rng.integers(120,size=6).tolist()
        else:
            if name=='cover':
                positions=[0,2,4,3,2,1][::(-1 if j%2 else 1)]
                ids=rng.choice(np.arange(1,12),size=6,replace=False)
            else:
                positions=[0,1,2,3,4,3]
                ids=rng.permutation(11)[:6]+1
            order=[int(10*i+2*p+r) for i,p,r in zip(ids,positions,rng.integers(2,size=6),strict=True)]
        x.append(order)
    return x,seed


def infer_gauge(x,y):
    require(x[2:20]==layout())
    shown=np.asarray(y,dtype='i8')-(y[0][0]-4)
    T,L,R,P,Q,half={},{},{},{},{},{}
    for i,(z0,z1,z2,z3,z4,z5) in enumerate(shown[2:13].tolist(),start=1):
        T[i]=z0
        L[i]=z1-4
        Q[i]=z1+z0-z2
        R[i]=z3-4-(z2-z0)
        P[i]=z3+z0-z4
        half[i]=z5-4-(z4-z0)
    edge={}
    for word,reading in zip(x[13:20],shown[13:20].tolist()):
        (_,j,_,_,u,v)=[i//10 for i in word]
        h1,h2,h3,h4,h5,h6=reading
        edge[1,j]=h2-T[j]-R[1]+P[j]
        edge[j,1]=h3-T[1]-h2+T[j]-R[j]+P[1]
        edge[u,v]=h6-T[v]-h5+T[u]-L[u]+Q[v]
        require(h1==T[1] and h4-h3==4 and h5-h4==T[u]-Q[u])
    require(len(edge)==21 and set(edge.values())<={0,1})
    matrix=[[edge[i,1]^edge[1,j]^edge[1,1] for j in range(1,12)] for i in range(1,12)]
    ends=[[P[i],Q[i],L[i],R[i],T[i],half[i]] for i in range(1,12)]
    return ends,matrix


def compare_gauge(t,spec):
    ends,contacts=infer_gauge(t['x'],t['y'])
    parts=profiles(spec)[1:]
    expect=[[a[0],a[2],a[3],a[5],max(a[3:6]),max(a[3:5])] for a in parts]
    require(ends==expect,'measured endpoints')
    true=[[int(p[-1]*q[-2]==2) for q in parts] for p in parts]
    require(contacts==true,'contact law')
    return sha([ends,contacts])


def verify(t,name):
    x,y=t['x'],t['y']
    require(type(x) is type(y) is list and len(x)==len(y)==32 and x[:2]==OPEN)
    for group,lo,hi in ((x,0,119),(y,1,37)):
        require(all(type(row) is list and len(row)==6 and
                all(type(c) is int and lo<=c<=hi for c in row) for row in group))
    require(sha([x,y])==t['sha'] and all(t[k]==v for k,v in PRICES.items()))
    require(t['seals']==[sha([x[:j],y[:j],word]) for j,word in enumerate(x)])
    require(t['ok'] is eligible(t['cost']))
    eligible(t['replay'])
    if name in FIXED:
        require((x,t['stream'])==schedule(name,t['g']))
        guess=simulate([0,[]],x)[0]
        guess[1:]+=y[0][0]-4
        require(t['events']==guess.tolist(),'fixed pre-reply forecasts')
    spec,shift=world(t['g'],t['k'])
    require(shift==y[0][0]-4)
    v=simulate(spec,x)[0]
    require((v+shift).tolist()==y)
    require([[h+shift for h,_,_ in scalar(spec,w)] for w in x]==y)
    return spec,shift


def audit(root,b):
    count=Counter()
    checks=[]
    totals=Counter()
    for t in archive(root,'buy-'+b):
        spec,shift=verify(t,b)
        measured=reference(spec)
        vm=machine(lower(measured))
        require((execute(vm,measured,t['x'])+shift).tolist()==t['y'])
        for x in goals(t['g']):
            z=execute(vm,measured,x)
            require(z.tolist()==[[a for a,_,_ in scalar(spec,w)] for w in x.tolist()])
        checks.append([t['sha'],compare_gauge(t,spec) if b=='gauge' else None])
        count['eligible']+=int(t['ok'])
        count['replay_miss']+=int(not eligible(t['replay']))
        count['max_cpu']=max(count['max_cpu'],t['cost']['cpu'])
        count['max_kib']=max(count['max_kib'],t['cost']['kib'])
        totals.update({k:t[k] for k in PRICES})
    return dict(cost=totals,counts=count,digest=sha(checks))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,b) for b in a.buyers},indent=2,sort_keys=True))
