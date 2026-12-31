"""Reconstruct acquisition chronology and repeated observations independently."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import FIRST,HERE,OPEN,D01,archive,eligible,goals,noise,require,scalar,sha,signal,world
    from .read_machine import Machine,lower
else:
    from read_world import FIRST,HERE,OPEN,D01,archive,eligible,goals,noise,require,scalar,sha,signal,world
    from read_machine import Machine,lower

FIXED=('plain','cover','local')
TARIFF=dict(moves=448,resets=32,positions=128,coordinates=256,commits=128,reads=32,
            replies=128,extra_moves=0)


def schedule(g,b):
    seed=[45372,FIXED.index(b),g-FIRST]
    r=np.random.default_rng(seed)
    x=OPEN.copy()
    for size in (14,16):
        if b=='plain':
            x.extend(r.integers(256,size=(size,4)).tolist())
        elif b=='cover':
            cells=np.array([2*i+32*j for j in range(8)for i in range(8)])
            offset=r.integers(2,size=(2,64))
            u=r.permutation(cells+offset[0]+16*offset[1])
            x.extend(u[:4*size].reshape(size,4).tolist())
        else:
            pos=r.integers(16,size=(size,2))
            deltas=r.integers(-3,4,size=(3,size,2))
            block=[]
            for start,changes in zip(pos,deltas.transpose(1,0,2)):
                a,c=map(int,start)
                w=[a+16*c]
                for dx,dy in changes:
                    a=max(0,min(15,a+int(dx)))
                    c=max(0,min(15,c+int(dy)))
                    w.append(a+16*c)
                block.append(w)
            x.extend(block)
    return x,seed


def fixed_events(x,y):
    base=signal(D01,x)[0]
    change=np.where(np.asarray(y)==base,1,-1).sum(axis=1)
    prior=np.r_[0,np.cumsum(change)[:-1]]
    return [dict(forecast=(w^int(v<0)).tolist(),balance=int(v))for w,v in zip(base,prior)]


def verify(t,b):
    x,y=t['x'],t['y']
    require(type(x)is type(y)is list and len(x)==len(y)==len(t['events'])==32 and x[:2]==OPEN)
    for w,z in zip(x,y):
        require(type(w)is type(z)is list and len(w)==len(z)==4)
        require(all(type(v)is int and 0<=v<256 for v in w))
        require(all(type(v)is int and v in (0,1)for v in z))
    require(t['sha']==sha([x,y]))
    require(t['seals']==[sha([x[:i],y[:i],w])for i,w in enumerate(x)],'choice seals')
    require(all(type(t[k])is int and t[k]==v for k,v in TARIFF.items()))
    require(eligible(t['cost'])is t['ok'])
    eligible(t['replay'])
    if b in FIXED:
        require((x,t['stream'])==schedule(t['g'],b),'fixed schedule')
        require(t['events']==fixed_events(x,y),'precommitment')
    s,r=world(t['g'],t['k'])
    raw=signal(s,x)[0]
    require(raw.tolist()==[scalar(s,w)for w in x])
    require((raw^r^noise(t['g'])).tolist()==y,'measurement')
    return s,r


def run(root,b):
    stats=Counter()
    cases=[]
    seen=set()
    openings=defaultdict(dict)
    for t in archive(root,'buy-'+b):
        g,k=t['g'],t['k']
        s,r=verify(t,b)
        vm=Machine(lower(s))
        tests=goals(g)
        paid,raw=vm.release(t['x'],tests,s)
        require((paid^r^noise(g)).tolist()==t['y'])
        require([i for x in tests for w in x.tolist()for i in scalar(s,w)]==raw.tolist())
        for key in TARIFF:
            stats[key]+=t[key]
        stats['eligible']+=int(t['ok'])
        stats['replay_miss']+=int(not eligible(t['replay']))
        stats['max_cpu']=max(stats['max_cpu'],t['cost']['cpu'])
        stats['max_kib']=max(stats['max_kib'],t['cost']['kib'])
        seen.add(vm.metadata['sha'])
        openings[g][k]=t['y'][:2]
        cases.append([g,k,t['sha'],vm.metadata['sha'],sha(np.packbits(raw).tobytes())])
    for values in openings.values():
        require(values['Nearest']==values['Capture']==values['Shift'])
    return dict(stats=stats,distinct=len(seen),digest=sha(cases))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=FIXED)
    args=p.parse_args()
    print(json.dumps({b:run(args.root,b)for b in args.buyers},sort_keys=True,indent=2))
