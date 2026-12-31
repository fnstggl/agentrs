"""Check acquisition commitments, exposures, fixed schedules and forecasts."""
from collections import Counter,defaultdict
import argparse
from pathlib import Path
import json
import math
import numpy as np
if __package__:
    from .read_machine import Machine,lower
    from .read_world import FIRST,HERE,OPEN,D01,archive,eligible,goals,noise,require,scalar,sha,signal,world
else:
    from read_machine import Machine,lower
    from read_world import FIRST,HERE,OPEN,D01,archive,eligible,goals,noise,require,scalar,sha,signal,world

FIXED=('plain','cover','step')
TARIFF=dict(resets=32,keys=256,sensors=256,reads=32,replies=256,moves=576,extra_moves=0)


def schedule(t,b):
    seed=[791456,FIXED.index(b),t['g']-FIRST]
    require(t['stream']==seed)
    r=np.random.default_rng(seed)
    words=OPEN.copy()
    for key in ([] if b=='plain' else range(1+int(b=='step'),13)):
        path=([key]+[0]*7 if b=='cover' else [key,0,0,1,key,1,1,key])
        words.append([9*k+v for k,v in zip(path,r.permutation(9).tolist())])
    return words+r.integers(117,size=(32-len(words),8)).tolist()


def forecast(w,prior):
    if prior:
        y=prior[0]
        zero=sum(v for i,v in enumerate(y)if OPEN[0][i]%4)/5
        gain=sum(v for i,v in enumerate(y)if OPEN[0][i]%4==0)/3-zero
    else:
        gain,zero=1.,0.
    return [gain*i+zero for i in scalar(D01,w)]


def verify(t,b):
    x,y=t['x'],t['y']
    require(type(x) is type(y) is list and len(x)==len(y)==len(t['events'])==32 and x[:2]==OPEN)
    for w,z in zip(x,y):
        require(type(w) is type(z) is list and len(w)==len(z)==8)
        require(all(type(v) is int and 0<=v<117 for v in w))
        require(all(type(v) is float and math.isfinite(v) for v in z))
    require(sha([x,y])==t['sha'])
    require([sha([x[:i],y[:i],w])for i,w in enumerate(x)]==t['seals'])
    require(all(type(t[k]) is int and t[k]==v for k,v in TARIFF.items()))
    require(eligible(t['cost']) is t['ok'])
    eligible(t['replay'])
    if b in FIXED:
        require(x==schedule(t,b),'fixed choices')
        require(t['events']==[forecast(w,y[:j])for j,w in enumerate(x)],'forecasts')
    s,a,c=world(t['g'],t['k'])
    raw=signal(s,x)[0]
    require((a*raw+c+noise(t['g'])).tolist()==y,'observation process')
    require([scalar(s,w) for w in x]==raw.tolist())
    return s,a,c


def audit(root,b):
    charges=Counter()
    records=[]
    pairs=defaultdict(dict)
    seen=set()
    for t in archive(root,'buy-'+b):
        s,a,c=verify(t,b)
        group=t['g']
        pairs[group][t['k']]=t['y'][:2]
        raw=lower(s)
        vm=Machine(raw)
        if raw not in seen:
            vm.proof(s)
            seen.add(raw)
        field=goals(group)
        paid,goal=vm.release(t['x'],field,s)
        require((paid*a+c+noise(group)).tolist()==t['y'])
        require([v for q in field for w in q.tolist()for v in scalar(s,w)]==goal.tolist())
        for k in TARIFF:
            charges[k]+=t[k]
        charges['eligible']+=int(t['ok'])
        charges['max_cpu']=max(charges['max_cpu'],t['cost']['cpu'])
        charges['max_kib']=max(charges['max_kib'],t['cost']['kib'])
        charges['replay_miss']+=int(not eligible(t['replay']))
        records.append([group,t['k'],t['sha'],vm.metadata['sha'],sha(goal.astype('<i2').tobytes())])
    for opened in pairs.values():
        require(opened['Frame']==opened['Clutch']==opened['Bind'])
    return dict(charges=charges,distinct=len(seen),digest=sha(records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,b) for b in a.buyers},sort_keys=True,indent=2))
