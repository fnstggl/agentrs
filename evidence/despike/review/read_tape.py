"""Check legal observation streams, including prior command seals and display noise."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import FIRST,HERE,OPEN,archive,clean,display,eligible,perturb,require,scalar,sha,world
else:
    from read_world import FIRST,HERE,OPEN,archive,clean,display,eligible,perturb,require,scalar,sha,world

FIXED=('plain','spread','cover','entropy','paired')
PRICE=dict(moves=32*37,resets=32,samples=32*35,reads=32,replies=32*4,extra_moves=0)


def fixed(g,buyer):
    seed=[91023,FIXED.index(buyer),g-FIRST]
    rng=np.random.default_rng(seed)
    out=list(OPEN)
    if buyer=='plain':
        out.extend(rng.integers(8,size=(30,35)).tolist())
    elif buyer=='paired':
        for _ in range(15):
            first=rng.integers(8,size=35)
            out.append(first.tolist())
            first[rng.choice(31,5,replace=False)]^=4
            out.append(first.tolist())
    else:
        counts={'spread':[4]*8,'cover':[13]+[1]*6+[13],'entropy':[12,2,1,1,1,1,2,12]}
        base=[v for v,k in enumerate(counts[buyer])for _ in range(k)]
        for _ in range(30):
            a=rng.permutation(base)
            out.append(a[np.arange(35)%32].tolist())
    return out,seed


def prior_events(x,y,seals):
    latest=np.asarray(x)[:,-4:]
    plus=np.cumsum(np.count_nonzero(latest==y,axis=1))
    minus=np.cumsum(np.count_nonzero(7-latest==y,axis=1))
    before=np.r_[0,(plus-minus)[:-1]]
    return [dict(n=i,before=seals[i],balance=int(v),
                 forecast=display(latest[i],int(v<0)).tolist())for i,v in enumerate(before)]


def legal(t):
    x,y=t['x'],t['y']
    require(type(x)is list and type(y)is list and x[:2]==OPEN)
    require(len(x)==len(y)==len(t['events'])==32)
    for a,n in ((x,35),(y,4)):
        for row in a:
            require(type(row)is list and len(row)==n and all(type(z)is int and 0<=z<8 for z in row))
    require(t['sha']==sha([x,y]))
    seals=[sha([x[:i],y[:i],w])for i,w in enumerate(x)]
    require(t['seals']==seals)
    for i,event in enumerate(t['events']):
        require(event['n']==i and event['before']==seals[i])
        require(len(event['forecast'])==4)
    require(all(type(t[k])is int and t[k]==v for k,v in PRICE.items()))
    require(eligible(t['cost'])is t['ok'])
    eligible(t['replay'])


def verify(t,buyer):
    legal(t)
    x,y=t['x'],t['y']
    if buyer in FIXED:
        require((x,t['stream'])==fixed(t['g'],buyer),'fixed schedule')
        require(t['events']==prior_events(x,y,t['seals']),'prefix forecast')
    s,r=world(t['g'],t['k'])
    exact=clean(s,x)
    require(exact.tolist()==[scalar(s,w)for w in x],'point recurrence')
    require(((display(exact,r)+perturb(t['g']))%8).tolist()==y,'noisy output')
    return s,r


def run(root,buyer):
    stats=Counter()
    data=[]
    for t in archive(root,'buy-'+buyer):
        s,pol=verify(t,buyer)
        x,y=t['x'],np.asarray(t['y'])
        raw=display(clean(s,x),pol)
        for k in PRICE:
            stats[k]+=t[k]
        stats['eligible']+=int(t['ok'])
        stats['max_cpu']=max(stats['max_cpu'],t['cost']['cpu'])
        stats['max_kib']=max(stats['max_kib'],t['cost']['kib'])
        stats['replay_over']+=int(not eligible(t['replay']))
        stats['altered']+=int(np.sum(raw!=y))
        if buyer in FIXED:
            pred=np.array([e['forecast']for e in t['events']])
            stats['matches']+=int((pred==y).sum())
            stats['forecast_ties']+=sum(e['balance']==0 for e in t['events'])
        if buyer=='paired':
            actual=raw[2::2]!=raw[3::2]
            apparent=y[2::2]!=y[3::2]
            stats[t['k']+'_changed']+=int(actual.sum())
            stats[t['k']+'_unreliable']+=int((actual!=apparent).sum())
        data.append([t['g'],t['k'],t['sha'],sha(t['events']),sha(raw.tolist())])
    return dict(stats=stats,digest=sha(data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=FIXED)
    o=p.parse_args()
    print(json.dumps({b:run(o.root,b)for b in o.buyers},sort_keys=True,indent=2))
