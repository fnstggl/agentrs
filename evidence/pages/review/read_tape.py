"""Verify the public purchase stream, openings, observations and fixed decisions."""
from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import FIRST,HERE,OPEN,D01,archive,clean,eligible,perturb,require,scalar,sha,world
else:
    from read_world import FIRST,HERE,OPEN,D01,archive,clean,eligible,perturb,require,scalar,sha,world

FIXED=('plain','cover','pairs')
PRICE=dict(moves=32*20,resets=32,styles=192,heights=192,placements=192,reads=32,replies=192,extra_moves=0)


def pair(i,j):
    return [8*i+5,8*j+2,8*i+3,8*i,8*i,8*j+6]


def fixed(g,name):
    seed=[33081,FIXED.index(name),g-FIRST]
    r=np.random.default_rng(seed)
    if name=='plain':
        return OPEN+r.integers(224,size=(30,6)).tolist(),seed
    rows=list(OPEN)
    for size in (14,16):
        if name=='pairs':
            a,b,c,d=r.choice(28,4,replace=False).tolist()
            rows.extend((pair(a,b),pair(c,d)))
            size-=2
        paths=[z for _ in range(4)for z in r.permutation(28).tolist()]
        for i in range(0,6*size,6):
            offsets=([0,7]*3 if name=='pairs'else r.permutation([0,1,2,5,6,7]).tolist())
            rows.append([8*j+h for j,h in zip(paths[i:i+6],offsets,strict=True)])
    return rows,seed


def legal(t):
    x,y=t['x'],t['y']
    require(type(x)is type(y)is list and x[:2]==OPEN)
    require(len(x)==len(y)==len(t['events'])==32)
    for rows,limit in ((x,224),(y,2)):
        for z in rows:
            require(type(z)is list and len(z)==6 and all(type(v)is int and 0<=v<limit for v in z))
    require(t['sha']==sha([x,y]))
    seals=[sha([x[:i],y[:i],word])for i,word in enumerate(x)]
    require(t['seals']==seals)
    for i,e in enumerate(t['events']):
        require(e['n']==i and e['before']==seals[i]and len(e['forecast'])==6)
    require(all(type(t[k])is int and t[k]==v for k,v in PRICE.items()))
    require(eligible(t['cost'])is t['ok'])
    eligible(t['replay'])


def fixed_events(t):
    z=clean(D01,t['x'])
    skill=6-2*np.count_nonzero(z!=t['y'],axis=1)
    balance=np.r_[0,np.cumsum(skill)[:-1]]
    return [dict(n=n,before=t['seals'][n],balance=int(c),forecast=(z[n]^int(c<0)).tolist())
            for n,c in enumerate(balance)]


def verify(t,buyer):
    legal(t)
    x,y=t['x'],t['y']
    if buyer in FIXED:
        require((x,t['stream'])==fixed(t['g'],buyer),'schedule')
        require(t['events']==fixed_events(t),'forecasts')
    s,f=world(t['g'],t['k'])
    z=clean(s,x)
    require(z.tolist()==[scalar(s,a)for a in x])
    require(((z^f)^perturb(t['g'])).tolist()==y,'return')
    return s,f


def run(root,buyer):
    stats=Counter()
    refs=[]
    for t in archive(root,'buy-'+buyer):
        s,f=verify(t,buyer)
        raw=clean(s,t['x'])^f
        for k in PRICE:stats[k]+=t[k]
        stats['altered']+=int(np.count_nonzero(raw!=t['y']))
        stats['eligible']+=int(t['ok'])
        stats['replay_miss']+=int(not eligible(t['replay']))
        stats['max_cpu']=max(stats['max_cpu'],t['cost']['cpu'])
        stats['max_kib']=max(stats['max_kib'],t['cost']['kib'])
        if buyer in FIXED:
            pred=np.array([e['forecast']for e in t['events']])
            stats['ties']+=sum(e['balance']==0 for e in t['events'])
            stats['matches']+=int(np.count_nonzero(pred==t['y']))
        if buyer=='pairs'and s[0]>=2:
            rows=np.array(t['x'])[[2,3,16,17]]
            gap=np.count_nonzero(clean(s,rows)!=clean([5-s[0],0,s[2]],rows),axis=1)
            require(np.isin(gap,(0,3)).all())
            stats['different_class']+=int(np.count_nonzero(gap))
        refs.append([t['g'],t['k'],t['sha'],sha(t['events']),sha(raw.tolist())])
    return dict(stats=stats,digest=sha(refs))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:run(a.root,b)for b in a.buyers},sort_keys=True,indent=2))
