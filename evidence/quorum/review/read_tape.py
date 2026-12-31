"""Independent paid data, protocol and marginal Once-support review."""
import argparse
from collections import Counter
from itertools import combinations
from math import prod
from pathlib import Path
import json
import numpy as np
if __package__:
    from .read_world import (FIRST,FULL,POWERS,archive,digest,eligible,goals,require,
                             scalar,trace,verify_masks,world)
    from .read_machine import exercise,lower,machine
else:
    from read_world import (FIRST,FULL,POWERS,archive,digest,eligible,goals,require,
                            scalar,trace,verify_masks,world)
    from read_machine import exercise,lower,machine

FIXED=('plain','balanced','sparse','code')
SEED=dict(zip(FIXED,(0,1,2,5)))
PAL=[1477,907,1814,1581,1115,183,366,732,1464,881,1762]
TRIPLES=np.array(list(combinations(range(12),3)))
BILL=dict(moves=192,resets=32,pulses=64,loads=64,replies=32,input_bits=384,output_bits=384,
          extra_moves=0)


def fixed(name,g):
    seed=[341165,SEED[name],g-FIRST]
    choices=[0,FULL]+(PAL if name=='code' else [])
    pool=np.arange(1,FULL)
    if name!='plain':
        wt=3 if name=='sparse' else 6
        pool=pool[[i.bit_count()==wt for i in pool]]
    # Deduplicate by complement orbits, preserving the first permutation location.
    seen={min(i,i^FULL) for i in choices}
    for draw in np.random.default_rng(seed).permutation(pool):
        i=int(draw)
        key=min(i,i^FULL)
        if key not in seen:
            seen.add(key)
            choices.append(i)
        if len(choices)==32:
            break
    return choices,seed


def tables(x):
    a,b,c=TRIPLES.T
    fields=(np.asarray(x)[:,None]&POWERS)!=0
    return ((fields[:,a]&fields[:,b])|(fields[:,a]&fields[:,c])|(fields[:,b]&fields[:,c]))


def once(x,y):
    raw=np.asarray(y)^y[0]
    observed=(raw[:,None]&POWERS)!=0
    votes=tables(x)
    compatible=(observed[:,:,None]==votes[:,None,:]).all(0)
    allowed=(TRIPLES[None]!=np.arange(12)[:,None,None]).all(2)
    return (compatible&allowed).sum(1).tolist()


def verify(t,name):
    x,y=t['x'],t['y']
    verify_masks(x)
    verify_masks(y)
    require(len(x)==len(y)==32 and x[:2]==[0,FULL])
    require(y[0] in (0,FULL) and y[1]==(y[0]^FULL))
    require(t['sha']==digest([x,y]) and all(t[k]==v for k,v in BILL.items()))
    require(t['ok'] is eligible(t['cost']))
    eligible(t['replay'])
    require(t['seals']==[digest([x[:i],y[:i],m]) for i,m in enumerate(x)])
    if name in FIXED:
        require((x,t['stream'])==fixed(name,t['g']))
        require(t['events']==[[m,m^(y[0] if i else 0)] for i,m in enumerate(x)])
    truth,flip=world(t['g'],t['k'])
    answers=trace(truth,x,2)[:,-1]^(FULL*flip)
    require(answers.tolist()==y and [scalar(truth,m,2)^y[0] for m in x]==y,'actual observations')
    return truth,flip


def audit(root,name):
    accounting=Counter()
    groups={}
    measures=Counter()
    markers=[]
    for t in archive(root,'buy-'+name):
        spec,f=verify(t,name)
        g,k=t['g'],t['k']
        vm=machine(lower(spec))
        exercise(vm,spec,t['x'],2,(0,1,31))
        for n,w in goals(g):
            z=exercise(vm,spec,w,n,(0,127))
            require((z[:,-1]==[scalar(spec,int(v),n) for v in w]).all())
        accounting.update({q:t[q] for q in BILL})
        measures['eligible']+=int(t['ok'])
        measures['max_cpu']=max(measures['max_cpu'],t['cost']['cpu'])
        measures['max_kib']=max(measures['max_kib'],t['cost']['kib'])
        measures['replay_over_cap']+=int(not eligible(t['replay']))
        markers.append(t['sha'])
        for limit in (16,32):
            masks=t['x'][:limit]
            key=f'{k} {limit}'
            report=groups.setdefault(key,dict(usable=[],once=[]))
            count=len({min(m,FULL-m) for m in masks})-1
            report['usable'].append(count)
            sizes=once(masks,t['y'][:limit])
            report['once'].append(prod(sizes))
            if k=='Once':
                require(min(sizes)>0)
                report.setdefault('forced_rows',[]).append(sizes.count(1))
    return dict(bill=accounting,receipts=digest(markers),summary=measures,groups=groups)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({m:audit(a.root,m) for m in a.buyers},sort_keys=True,separators=(',',':')))
