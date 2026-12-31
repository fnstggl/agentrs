"""Rival prefix and work checks, independent layer order and paid losses."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse
import math
import json
import numpy as np
if __package__:
    from .read_world import HERE,archive,ols,require,sha,signal
    from .read_tape import verify
else:
    from read_world import HERE,archive,ols,require,sha,signal
    from read_tape import verify

NAMES=('subset_arcs','full_ticks','expansions','expansion_ticks','collapsed','pruned',
       'projection_ticks','projection_candidates','contexts','query_states','sensor_options',
       'pairs','diversity_skips','updated_pairs','forecast_ticks','bounded')
BUYERS=('plain','cover','step','active','probe','rival')
PAIRS=112*111//2


@lru_cache(None)
def layers(n):
    allsets=np.arange(2**n,dtype='i8')
    count=np.array([int(s).bit_count()for s in allsets])
    return [(a,b,np.where((a[:,None]&b)!=0,a[:,None]^b,0))
            for i in range(1,n+1)for a,b in [(allsets[count==i],1<<np.arange(n))]]


def order(x):
    """Optimal weighted release order by dynamic programming in increasing set size."""
    ids=sorted(set(int(t)//9 for w in x for t in w)-{0})
    n=len(ids)
    value=np.zeros(1<<n,dtype='i8')
    bits={a:1<<j for j,a in enumerate(ids)}
    for w in x:
        seen=set()
        mask=0
        for cmd in w:
            k,i=divmod(cmd,9)
            if k:
                seen.clear()
                mask|=bits[k]
            value[mask]+=1 if i in seen else 3
            seen.add(i)
    for j in range(n):
        z=value.reshape(-1,2,1<<j)
        z[:,1]+=z[:,0]
    total=np.zeros_like(value)
    for subset,b,prev in layers(n):
        total[subset]=value[subset]+total[prev].max(1)
    s=len(total)-1
    back=[]
    while s:
        v,k=max((total[s^b],-h)for h,b in bits.items()if s&b)
        s^=bits[-k]
        back.append(-k)
    return back[::-1]


def counts(keys,solve):
    widths=(384,4096,8192) if solve else (96,256,384)
    dropped=np.zeros((3,12),dtype=int)
    kept=dropped.copy()
    collapsed=0
    for i,(actions,limit) in enumerate(zip((24,47,94),widths)):
        alive=1
        for j in range(keys):
            collapsed+=alive*i
            next_size=min(alive*actions,limit)
            dropped[i,j]=alive*actions-next_size
            kept[i,j]=alive=next_size
    return kept,dropped,collapsed


def metering(work,n,d,solve):
    keep,drop,free=counts(d,solve)
    require(work['full_ticks']==8*n*(1+int(solve)))
    require(work['collapsed']==free and work['expansions']==int(keep.sum()+drop.sum()))
    require(work['pruned']==drop.sum()and 0<=work['bounded']<=work['pruned'])
    require(work['subset_arcs']==d*2**(d-1))
    require(0<=work['expansion_ticks']<=8*n*(2*work['expansions']))
    if solve:
        require(keep.tolist()==work['kept'] and drop.tolist()==work['dropped'])
        require(work['projection_ticks']==672*work['projection_candidates'])
        require(work['projection_candidates']>=193)
    else:
        require(work['contexts']==2+keep[:,d-1].sum())
        require(work['projection_ticks']==work['projection_candidates']==0)
        require(work['forecast_ticks']==896)
        opts=work['sensor_options']
        require(opts%9==0 and work['pairs']==PAIRS*(opts//9))
        require(work['updated_pairs']%PAIRS==0 and 8<=work['updated_pairs']//PAIRS<=64)
        require(work['query_states']==112*(opts//9+work['updated_pairs']//PAIRS))
        require(0<=work['diversity_skips']<=opts)


def proposals(root):
    data=[]
    stats=Counter()
    for t in archive(root,'buy-rival'):
        verify(t,'rival')
        total=Counter()
        for n,(w,e) in enumerate(zip(t['x'],t['events'],strict=True)):
            require(e['n']==n and e['before']==t['seals'][n])
            require(len(e['forecast'])==8 and max(map(abs,e['forecast']))<=1.4+1.e-10)
            require(all(type(k)is int and k>=0 for k in e['counts']))
            bill=dict(zip(NAMES,e['counts'],strict=True))
            total.update(bill)
            if n<2:
                require(e['forecast']==[0.]*8 and not any(e['counts']))
                continue
            keys=[cmd//9 for cmd in w]
            require(max(keys)<=min(n,12))
            if n<13:
                require(n in keys[:2] and e['temperature']==1.08)
            require(0<e['confidence']<=1 and e['mode'] in range(4))
            require(1<=e['temperature']<=5)
            gain=e['separation']
            require(len(gain)==8 and 0<=min(gain)<=max(gain)<=1.000001)
            require(all(a<=b for a,b in zip(gain,gain[1:])))
            metering(bill,n,min(n-1,12),False)
            stats['random_fallback']+=int(gain[-1]==0)
            stats['decisions']+=1
            data.append([t['sha'],e['before'],e['counts'],e['mode']])
        require(dict(total)==t['work'])
    return dict(stats=stats,sha=sha(data))


def raw_loss(spec,x,y,which):
    t=np.ravel(y)
    f=signal(spec,x)[0].ravel()
    if which=='peak' and spec[0]==0:
        return min(float(np.square(a*f-t).sum())for a in (-1,1))
    a,b=ols(f,t)
    if which=='peak':
        sign=-1 if a<0 else 1
        a=sign*np.clip(abs(a),.90,1.10)
        b=(t-a*f).mean()
        if abs(b)>.3:
            b=np.clip(b,-.3,.3)
            if f@f:
                a=sign*np.clip(sign*(f@(t-b))/(f@f),.90,1.10)
    return float(np.square(a*f+b-t).sum())


def branches(root,b):
    rows=[]
    stats=Counter()
    stages=[archive(root,m+'-'+b)for m in ('buy','beam','base','hub')]
    for t,f,v,h in zip(*stages,strict=True):
        require(t['sha']==f['sha']==v['sha']==h['sha'])
        for n,tag in ((16,''),(32,'-cold')):
            if b!='probe':
                hub=h['arms']['hub'+tag]
                backup=v['arms']['consensus'+tag]
                require(hub['work']==dict(fallback='missing scans'))
                require(hub['s']==backup['s'] and hub['raw']==backup['raw'])
                require(all(hub['cost'][j]>=backup['cost'][j]for j in backup['cost']))
                stats['fallback']+=1
            arm=f['arms']['beam'+tag]
            work=arm['work']
            x,y=t['x'][:n],t['y'][:n]
            labels=order(x)
            require(labels+[0]*(12-len(labels))==work['order'])
            metering(work,n,len(labels),True)
            law=work['law_mass']
            require(len(law)==4 and min(law)>=0 and abs(sum(law)-1)<1.e-9)
            require(0.<work['mass']<=law[work['peak'][0]]+1.e-10)
            for k in ('peak','medoid'):
                option=f['arms'][k+tag]
                require(option['s']==work[k] and option['work']==work)
            for k,s in [('peak',work['peak']),('output',arm['s'])]:
                cost=raw_loss(s,x,y,k)
                delta=abs(cost-work[k+'_loss'])
                require(delta<1.e-9,'role loss')
                stats['max_loss_diff']=max(stats['max_loss_diff'],delta)
            require(0<=work['medoid_gain']<=work['projected_gain']<=1)
            for z in ('medoid_gain','projected_gain'):
                g=work[z]*2*672*192
                require(abs(g-round(g))<1.e-8,'integer gain')
            stats['fits']+=1
            stats['extensions']+=work['expansions']
            stats['bounded']+=work['bounded']
            stats['improved']+=int(work['medoid_gain']<work['projected_gain'])
            rows.append([n,t['sha'],labels,arm['sha'],sha(work)])
    return dict(stats=stats,sha=sha(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=BUYERS)
    args=p.parse_args()
    checks=dict(buy=proposals(args.root))
    checks.update({b:branches(args.root,b) for b in args.buyers})
    print(json.dumps(checks,sort_keys=True,indent=2))
