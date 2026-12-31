"""Check acquisition commitments, exposures, fixed schedules and forecasts."""
from collections import Counter,defaultdict
import argparse
from pathlib import Path
import json
import math
import numpy as np
if __package__:
    from .read_machine import Machine,lower
    from .read_world import FIRST,HERE,OPEN,archive,eligible,goals,noise,require,scalar,sha,signal,world
else:
    from read_machine import Machine,lower
    from read_world import FIRST,HERE,OPEN,archive,eligible,goals,noise,require,scalar,sha,signal,world

FIXED=('plain','cover','single')
TARIFF=dict(resets=32,drives=192,masks=192,reads=32,presets=192,binary=1920,replies=192,
            moves=448,extra_moves=0)


def schedule(g,b):
    seed=[819259,FIXED.index(b),g-FIRST]
    r=np.random.default_rng(seed)
    if b=='plain':
        return OPEN+r.integers(8192,size=(30,6)).tolist(),seed
    words=OPEN.copy()
    triples=[m for m in range(32) if m.bit_count()==3]
    for j in range(30):
        repeat,preset=divmod(j,8)
        response=1<<r.permutation(5)
        active=1<<r.permutation(5)
        x=list(active|np.roll(active,-2))+[int(r.choice(triples))]
        if b=='cover':
            m=list((response|np.roll(response,-2))^31)+[31]
        else:
            m=list(response)+[1<<repeat]
        words.append([int((preset<<10)|((v^(31*(repeat%2)))<<5)|w)for v,w in zip(x,m,strict=True)])
    return words,seed


def forecast(w,y):
    bias=sum(y[0])/6 if y else 0.
    step=(y[1][5]-bias)/40*8 if len(y)>=2 else 8.
    return [bias+step*sum((z>>i)&(z>>(i+5))&1 for i in range(5))for z in w]


def verify(t,b):
    x,y=t['x'],t['y']
    require(type(x) is type(y) is list and len(x)==len(y)==len(t['events'])==32 and x[:2]==OPEN)
    for w,z in zip(x,y):
        require(type(w) is type(z) is list and len(w)==len(z)==6)
        require(all(type(v) is int and 0<=v<8192 for v in w))
        require(all(type(v) is float and math.isfinite(v) for v in z))
    require(sha([x,y])==t['sha'])
    require([sha([x[:i],y[:i],w])for i,w in enumerate(x)]==t['seals'])
    require(all(type(t[k]) is int and t[k]==v for k,v in TARIFF.items()))
    require(eligible(t['cost']) is t['ok'])
    eligible(t['replay'])
    if b in FIXED:
        require((x,t['stream'])==schedule(t['g'],b),'fixed choices')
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
        require(opened['Fade']==opened['Trail'])
    return dict(charges=charges,distinct=len(seen),digest=sha(records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,b) for b in a.buyers},sort_keys=True,indent=2))
