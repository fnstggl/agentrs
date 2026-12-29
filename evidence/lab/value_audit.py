"""Predeclared two-move development audit. Hold the first press fixed for all arms."""
import json
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
from .train import snapshot
from .policy import Buyer,Margins,features,investigate
from .forks import practice
from .conditional import actual
from .rollout import choice
from .core import zero
from .worlds.bench import READ,STOP,press,Console
from .worlds.pairs import twins,motion
from .oracle import support
from .plan import marginal
from .deploy import Challenge
from .cost import Meter
from .schema import require
PRICES=(30,210,480,520)
ARMS=('buyer','shift','shuffle','always','stop','marginal')


def weights(folder,seed,k=10000):
    with np.load(Path(folder)/f'policy_{seed}_0_{k}.npz',allow_pickle=False) as f:
        w=dict(f)
    original=next(r for r in map(json.loads,Path('pilot.jsonl').read_text().splitlines())
                  if r['seed']==seed and not r['shuffled'])
    require(snapshot(w,None,seed,k,False)==next(x['hash'] for x in original['snapshots'] if x['k']==k))
    return w


def shuffled(rows,seed):
    rng=np.random.default_rng(seed+117)
    # Within operation and horizon so that only state dependence is cut.
    groups={}
    for x,y in rows:
        groups.setdefault(x[0],[]).append(y)
    for g in groups.values():
        rng.shuffle(g)
    return Margins().fit([(x,groups[x[0]].pop()) for x,_ in rows])


def audit(seed,w,est,sh,n=32):
    m=Meter()
    rows=[]
    for i in range(n):
        pair=twins(510000000+seed*1000+i,hidden=False)
        start=Console(pair[0],2).reset()
        _,_,p,_,_=choice(w,[start],zero(1),None)
        first=press(int(np.argmax(p[0,:6])))
        m.add('verification',calls=1)
        for price in PRICES:
            views=[]
            xs=[]
            for j in range(6):
                wires=motion(tuple((h+j)%6 for h in range(6)))
                ws=[replace(t,movement=wires,fees=(5,price,20)) for t in pair]
                b=Console(ws[0],2)
                v=b.reset()
                post,fee=b.step(first)
                views.append(post)
                xs.append((v,ws))
            m.add('verification',steps=6,fees=30)
            for j,(v,ws) in enumerate(xs):
                post=views[j]
                gross=est.value(features(v,post,READ))
                net=investigate(est,v,post)
                decisions=[net[READ]>0,investigate(est,v,views[(j+1)%6])[READ]>0,
                           investigate(sh,v,post)[READ]>0,True,False,marginal(post)==READ]
                # Return for each legal decision in the final binary subproblem.
                out=[]
                for world in ws:
                    box=Challenge(world,support(ws),2)
                    require(box.reset()==v and box.step(first)[0]==post)
                    out.append([actual(box,first,cmd)[0] for cmd in (STOP,READ)])
                m.add('verification',calls=4,steps=10,fees=30+2*price,readings=2,fits=4)
                rows.append([i,j,price,first[1][0],gross,[int(a) for a in decisions],out])
    m.tick('verification')
    return dict(seed=seed,rows=rows,verify=asdict(m.bill()))


def run(folder,seed):
    w=weights(folder,seed)
    m=Meter()
    est,data=practice(seed,w,m)
    sh=shuffled(data,seed)
    m.add('training',updates=1)
    m.tick('training')
    return dict(**audit(seed,w,est,sh),training=asdict(m.bill()),examples=len(data))


def reduce(records):
    require([r['seed'] for r in records]==list(range(101,109)))
    panel=[]
    for r in records:
        seen=set()
        row=[]
        for i,j,c,b,g,a,out in r['rows']:
            require((i,j,c) not in seen and 0<=b<6)
            seen.add((i,j,c))
            s,y=np.array(out).T
            gain=y-s-c/1000
            a=np.array(a,dtype=bool)
            require(s.sum()==1 and a[0]==(g>c/1000))
            row.append(np.stack([a,a==(gain.mean()>0),(a[:,None]==(gain>0)).mean(1),
                                 np.where(a,y.mean(),s.mean()),s.mean()+a*gain.mean()-.005]))
        require(seen=={(i,j,c) for i in range(32) for j in range(6) for c in PRICES})
        panel.append([np.mean([z for z,x in zip(row,r['rows']) if x[2]==c],axis=0) for c in PRICES])
    arr=np.array(panel)
    rng=np.random.default_rng(71)
    indices=rng.integers(8,size=(20000,8))
    def bounds(d):
        return [float(d.mean()),*np.quantile(d[indices].mean(1),[.025,.975]).tolist()]
    pooled=arr[:,:3].mean(1)
    sign=bounds(pooled[:,1,0]-pooled[:,1,4])
    reward=bounds(pooled[:,4,0]-pooled[:,4,3])
    return dict(arms=ARMS,fields=['buy','expected_sign','individual_sign','quality','net'],
                prices={c:m.T.tolist() for c,m in zip(PRICES,arr.mean(0))},
                pooled=pooled.mean(0).T.tolist(),expected_over_constant=sign,net_over_always=reward,
                net_over_marginal=bounds(pooled[:,4,0]-pooled[:,4,5]),
                net_over_shift=bounds(pooled[:,4,0]-pooled[:,4,1]),
                net_over_shuffle=bounds(pooled[:,4,0]-pooled[:,4,2]),
                passed=sign[1]>0 and reward[1]>0)


if __name__=='__main__':
    import sys
    if len(sys.argv)==2:
        print(json.dumps(reduce(list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))),indent=2))
    else:
        for i in range(int(sys.argv[2]),int(sys.argv[3])):
            print(json.dumps(run(sys.argv[1],i),separators=(',',':')),flush=True)
