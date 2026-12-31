"""Independent compatible counts and sampled choices on the Rival orders."""
from collections import Counter
from itertools import permutations
from random import Random
from pathlib import Path
import argparse
import ctypes
import json
import math
import os
import numpy as np

if __package__:
    from .read_tapes import archive, check, display, tally, verify, sha
    from .read_search import P, K, best, choices
else:
    from read_tapes import archive, check, display, tally, verify, sha
    from read_search import P, K, best, choices

MENU=np.stack([best(i) for i in range(256)])
IDX={tuple(p):i for i,p in enumerate(P.tolist())}
ALL_REPEATED=[(k,k,k) for k in range(1,256) if k.bit_count()>=2]


def stream(n,groups):
    f=ctypes.CDLL(os.environ['ASSORTMENT_READ_RANDOM']).stream
    f.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    f.restype=None
    order=np.empty(groups,'i4')
    tape=np.empty(1024*7+2048,'u4')
    f(208370143+n,groups,order.ctypes.data,len(tape),tape.ctypes.data)
    return order,tape.astype('i8')


def registered(t):
    mode=t['y'][0].index(6)
    y=display(np.asarray(t['y']),-mode)
    x=t['x']
    if x[2]==[255]*3:
        u,v=sorted(range(8),key=lambda i:(-y[2,i],i))[:2]
        if y[2,v]==0:
            v=u
        z=255 if u==v else 255-2**u
        check(x[3]==[z-2**v]*2+[z])
        sticky=not y[3,v]
        if not sticky:
            check(y[3,v]>=y[2,v])
    elif x[2]==[1,255,255]:
        sticky=(y[2,0]==6 and x[3]==[2,255,255] and y[3,1]==6)
    else:
        check(x[2:4]==[[1,1,255],[2,2,255]])
        sticky=np.any(y[2]!=y[3])
    return int(sticky),y


def classes(w,y,work):
    alive=np.ones(K,bool)
    tested=0
    for row,obs in zip(w[::-1],y[::-1]):
        tested+=alive.sum()
        alive &= obs[row]>0
    ids=np.flatnonzero(alive)
    n=len(y)
    q=np.ascontiguousarray(w[:,ids].T)
    _,first,inverse,freq=np.unique(q.view('V'+str(n)).ravel(),return_index=True,
                                   return_inverse=True,return_counts=True)
    check([tested,len(ids),len(first)]==[work[k] for k in ('rank_trials','surviving_ranks','classes')])
    return ids,q,first,inverse,freq


def support(group,y,work,size,catalogue=None):
    # Independent recursion on arbitrary-size integer bit sets. Charge and caps are external.
    ids,q,first,inverse,freq=group
    n=len(y)
    order,tape=stream(n,len(first))
    order=np.argsort(first)[order]
    seq=q[first[order]]
    weights=freq[order].tolist()
    names=np.flatnonzero(y.ravel()).tolist()
    masks={z:int.from_bytes(np.packbits(seq[:,z//8]==z%8,bitorder='little').tobytes(),'little') for z in names}
    names.sort(key=lambda z:masks[z].bit_count())
    cells=(seq+8*np.arange(n)).tolist()
    demand=y.ravel().tolist()
    rows=[]
    scale=[]
    visits=0
    def visit(alive,picked,mass):
        nonlocal visits
        visits+=1
        if len(picked)==6:
            rows.append(picked)
            scale.append(mass)
            return
        low=K+1
        for z in names:
            if demand[z]:
                hits=alive & masks[z]
                votes=hits.bit_count()
                if not votes:
                    return
                if votes<low:
                    low=votes
                    active=hits
        while active:
            bit=active & -active
            active-=bit
            j=bit.bit_length()-1
            keep=alive
            for z in cells[j]:
                demand[z]-=1
                if demand[z]==0:
                    keep &= ~masks[z]
            visit(keep,picked+(j,),mass*weights[j]/(1+picked.count(j)))
            for z in cells[j]:
                demand[z]+=1
            alive-=bit
    check(work['exhausted']==1)
    visit((1<<len(first))-1,(),1.)
    check(len(rows)==work['leaves'] and visits==work['nodes'],'full cover status')
    check(len(rows)==len({tuple(sorted(r)) for r in rows}),'duplicate cover')
    cum=np.cumsum(scale)
    mass=cum[-1].item()
    if 'mass' in work:
        check(math.isclose(mass,work['mass'],rel_tol=1e-13),'class mass')
    raw=tape[:size*7].reshape(size,7)
    where=(np.arange(size)+raw[:,0]/2**32)*mass/size
    selected=np.asarray(rows)[np.searchsorted(cum,where).clip(max=len(rows)-1)]
    samples=order[selected]
    start=np.cumsum(freq)-freq
    sortedids=ids[np.argsort(inverse,kind='stable')]
    if catalogue is not None:
        catalogue['leaves']=order[np.array(rows)]
        catalogue['members']=np.split(sortedids,start[1:])
    ranks=sortedids[start[samples]+raw[:,1:]%freq[samples]]
    ranks.sort(axis=1)
    return ranks,tape[size*7:]


def predict(w,m,ids):
    masks=np.asarray(w)
    if not m:
        return MENU[masks[:,-1,None],ids]
    v=MENU[masks[:,0,None],ids]
    for q in masks.T[1:]:
        v=np.where((q[:,None]>>v)&1,v,MENU[q[:,None],ids])
    return v


def histogram(words,m,draws):
    ranks,index=np.unique(draws,return_inverse=True)
    lookup=predict(words,m,ranks)
    out=np.zeros((len(words),len(draws)),dtype='u4')
    for col in index.reshape(draws.shape).T:
        out+=np.uint32(1)<<(lookup[:,col].astype('u4')*3)
    return out


def diagnostic(m,n=0):
    # Reconstruct the ranker's synthetic law with independent MT19937 streams.
    if not m:
        return np.arange(1,256)[:,None],np.array(
            [840+255*{2:10,3:5,4:4}.get(i.bit_count(),0) for i in range(1,256)])
    rng=np.random.RandomState(165460017+n if n else 97134982)
    items=iter(rng.randint(0,2**32,80000,dtype='u4').tolist())
    def small():
        k=2+next(items)%3
        v=0
        while v.bit_count()<k:
            v|=1<<(next(items)%8)
        return v
    size=128 if n else 1024
    words=[[small() if i%2 else 1+next(items)%255 for _ in range(6)] for i in range(size)]
    return np.array(words),np.ones(size,int)


def unpack(bins):
    return ((bins[:,:,None]>>(3*np.arange(8,dtype='u4')))&7).astype('u1')


def pair_cost(hist,weights,rows):
    # A count distance equals the number of threshold disagreements in six binary tests.
    z=hist[:,rows]
    # Sum of unordered pair gaps from the linear coefficients of the sorted values.
    length=len(rows)
    ordered=np.sort(z,axis=1)
    coeff=np.arange(length)*2-length+1
    return int(weights@(ordered.sum(axis=2,dtype='i8')@coeff))


def check_menu(w,e,history,m,draws,random):
    n=len(history)
    work=e['work']
    candidates=ALL_REPEATED.copy()
    if m:
        extras=random[:384*3].reshape(384,3)%255+1
        extras[1::3,2]|=extras[1::3,0]|extras[1::3,1]
        extras[2::3,2]|=extras[2::3,1]
        candidates+=list(map(tuple,extras.tolist()))
    exclude={tuple(a) if m else (a[-1],)*3 for a in history}
    menu=[x for x in candidates if x not in exclude]
    check(work['menu']==len(candidates) and work['history_rejections']==len(candidates)-len(menu))
    check(work['offer_evaluations']==224*len(menu) and work['samples']==224)
    label=histogram(menu,m,draws)
    # Compute entropies by grouping all (offer,forecast) pairs.
    pairs=np.sort(label,axis=1)
    change=np.ones_like(pairs,dtype=bool)
    change[:,1:]=pairs[:,1:]!=pairs[:,:-1]
    pos=np.flatnonzero(change)
    widths=np.diff(np.r_[pos,label.size])
    p=widths/224
    entropy=np.bincount(pos//224,weights=-p*np.log2(p),minlength=len(menu))
    high=entropy.max()
    winner=int(np.argmax(entropy>=high-1e-12))
    gain=0.
    groups=pairs_tried=probes=0
    if high>1e-12:
        trials,weights=diagnostic(m,n)
        scores=unpack(histogram(trials,m,draws))
        baseline=pair_cost(scores,weights,np.arange(224))
        probes=len(trials)*224
        if baseline:
            gain=-1.
            for j in np.flatnonzero(entropy>=high-1/math.sqrt(224)):
                groups+=1
                z=label[j]
                loss=0.
                for b in np.unique(z):
                    keep=np.flatnonzero(z==b)
                    if len(keep)>1:
                        loss+=pair_cost(scores,weights,keep)/len(keep)
                        pairs_tried+=len(keep)*(len(keep)-1)//2
                utility=1.-loss*224/baseline
                if utility>gain+1e-12 or (abs(utility-gain)<=1e-12 and entropy[j]>entropy[winner]):
                    gain=utility
                    winner=int(j)
    check([groups,pairs_tried,probes]==[work[k] for k in ('shortlisted','risk_pairs','risk_trials')])
    check(w==list(menu[winner]) and work['chosen']==winner,'winner')
    check(abs(entropy[winner]-e['entropy'])<1e-12 and abs(max(0.,gain)-e['reduction'])<=5.1e-10)
    check(e['forecast']==[list(a) for a in sorted(Counter(label[winner].tolist()).items())])


def orders(root):
    draws=leaves=nodes=0
    for t in archive(root,'buy-rival'):
        verify('rival',t)
        mode,y=registered(t)
        x=t['x']
        check(len(t['events'])==32)
        common=[]
        score=Counter(mode=mode,orders=32,actions=160,settings=768,readings=256)
        table=None
        for n,(event,w) in enumerate(zip(t['events'],x)):
            check(event['before']==t['seals'][n] and event['n']==n)
            if n<=3:
                check(event['phase']==['offset','offset','leaders','law'][n])
                if n==2 and 6 in y[n]:
                    common=[y[n].tolist().index(6)]
                if n==3:
                    check(x[2]==[255]*3)
                    j=event['item']
                    check(event['forecast']=={'static_at_least':y[2,j],'sticky':0})
            elif not mode and common and len(common)<7:
                check(event['phase']=='common')
                remaining=255-sum(1<<a for a in common)
                check(w==[remaining]*3 and event['remaining']==remaining)
                if 6 in y[n]:
                    common.append(y[n].tolist().index(6))
                else:
                    common=[]
            elif not mode and len(common)==7:
                r=Random(234724176+n)
                check(event['phase']=='known' and w==[r.randrange(1,256) for _ in range(3)])
                check(event['forecast']==y[n].tolist())
            else:
                check(event['phase']=='entropy' and event['mode']==mode)
                if table is None:
                    table=choices(x)[mode]
                    score['table_entries']=255*K
                log=event['work']
                group=classes(table[:n],y[:n],log)
                sample,raw=support(group,y[:n],log,224)
                check_menu(w,event,x[:n],mode,sample,raw)
                score.update({k:z for k,z in log.items() if k!='chosen'})
                score['bound_calls']+=0
                draws+=1
                leaves+=log['leaves']
                nodes+=log['nodes']
        check(dict(score)==t['work'])
    return dict(decisions=draws,leaves=leaves,nodes=nodes)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(orders(p.parse_args().root),sort_keys=True,indent=2))
