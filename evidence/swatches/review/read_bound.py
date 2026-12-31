"""Finite compatibility diagnostics and conditional ceilings for reference tests."""
import argparse
import itertools
from pathlib import Path
from collections import Counter
import math
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check
SWAPS=[None,*itertools.combinations(range(64),2)]
ARR=np.tile(np.arange(64,dtype='u1'),(len(SWAPS),1))
for i,pair in enumerate(SWAPS[1:],1):
    ARR[i,list(pair)]=pair[::-1]


def structural():
    # An even vector uniquely represents each binary swatch. The graph is
    # the even half of a seven-cube with edges of xor weight exactly two.
    lifted=[v+64*(v.bit_count()%2) for v in m.KEYS]
    check(all((a^b).bit_count()%2==0 and (((a^b).bit_count()<=2)==m.NEAR[i,j])
              for i,a in enumerate(lifted) for j,b in enumerate(lifted)),'even frame')
    maps=np.array([[sum(((v>>j)&1)<<k for k,j in enumerate(axes[:6]))
                    for v in lifted] for axes in itertools.permutations(range(7))],dtype='u1')
    check(len(set(p.tobytes() for p in maps))==5040,'frames')
    # Maps fix zero and are linear. Checking distance to zero suffices.
    check((m.NEAR[0,maps]==m.NEAR[0]).all(),'preservation')
    check(np.sum((m.WEIGHT[maps]==m.WEIGHT).all(1))==720,'consensus subgroup')
    options=[[2,m.KEYS]]+[[3,p.tolist()] for p in m.FRAMES]
    samples=[m.witness(x,y) for x,y in itertools.combinations(options,2)]
    check(all(len(w)==4 for w in samples),'separation')
    gaps=np.logical_xor(m.NEAR[:,None,:],m.NEAR[None,:,:]).sum(2)
    least=int(gaps[gaps>0].min())
    check(least>4 and np.count_nonzero(gaps==0)==64,'graph motion')
    return dict(aliases=[64*5040,64*720],witnesses=len(samples),
                first=samples[0],last=samples[-1],min_gap=least)


def directly_known(x,y):
    # First two steps since a miss are pair comparisons under either rule.
    # Extra direct comparisons can also be known but are unnecessary here.
    edges={}
    for seq,bits in zip(x,y,strict=True):
        i=0
        for j in range(1,32):
            if j-i<=2 and seq[i]!=seq[j]:
                edge=tuple(sorted((seq[i],seq[j])))
                check(edges.setdefault(edge,int(bits[j]))==bits[j],'direct contradiction')
            if not bits[j]:
                i=j
    return edges


def local(spec,x,y,goal):
    p=np.asarray(spec[1],dtype='u1')
    seen=sorted(set(x.ravel()))
    unused=64-len(seen)
    span={0}
    for q in p[seen]:
        span.update([v^int(q^p[seen[0]]) for v in span])
    edges=directly_known(x,y)
    options=p[ARR]
    ids=np.arange(len(options))
    for (a,b),hit in edges.items():
        valid=m.NEAR[options[ids,a],options[ids,b]]==hit
        ids=ids[valid]
        if len(ids)==1:
            break
    check(len(ids)>0 and ids[0]==0,'true layout')
    # The canonical frame is last so the column order is A,C0,...,C6.
    available=[]
    choices=[]
    for v in range(8):
        mode=2 if v==0 else 3
        values=options[ids]
        if mode==3:
            values=m.FRAMES[v-1,values]
        same=(m.signals(mode,values[:,x])==y).all((1,2))
        available.append(bool(same[0]))
        choices.append(ids[same].tolist())
    check(available[0 if spec[0]==2 else 7],'truth retained')
    witness=None
    for j,matches in enumerate(choices):
        if not matches:
            continue
        i=matches[-1]
        alt=[2,options[i].tolist()] if not j else [3,m.FRAMES[j-1,options[i]].tolist()]
        test=m.witness(spec,alt)
        if test:
            errors=int(np.count_nonzero(m.simulate(spec,goal)!=m.simulate(alt,goal)))
            witness=[j,SWAPS[i],test,errors]
            break
    n=sum(map(len,choices))
    check((witness is not None)==(n>1),'distinct alternatives')
    return dict(frame=''.join(str(int(e)) for e in available),unseen=unused,
                span=len(span),direct=len(edges),counts=list(map(len,choices)),witness=witness)


def vote(layouts,goals):
    """Integer weights under the graph genie, counting Anchor seven times."""
    counts=np.zeros(goals.shape,dtype=np.int64)
    for batch in np.array_split(layouts,math.ceil(len(layouts)/64)):
        counts+=7*m.signals(2,batch[:,goals]).sum(0,dtype=np.int64)
        for frame in m.FRAMES:
            counts+=m.signals(3,frame[batch][:,goals]).sum(0,dtype=np.int64)
    scale=14*len(layouts)
    wrong=int(np.minimum(counts,scale-counts).sum())
    return [wrong,scale*goals.size,1-wrong/(scale*goals.size)]


def pairs_genie(p,goals,unseen):
    # Partition unseen keys into nine fixed exchange pairs. Reveal all
    # remaining structure modulo the pair graph automorphism group.
    check(len(unseen)>=18,'unseen')
    cases=np.tile(p,(512,1))
    for j,(a,b) in enumerate(zip(unseen[:9],unseen[-9:],strict=True)):
        rows=np.flatnonzero(np.arange(512)&(1<<j))
        cases[rows,a]=p[b]
        cases[rows,b]=p[a]
    check(len(set(row.tobytes() for row in cases))==512,'orbits')
    return vote(cases,goals)


def summarize(root,buyers):
    info=structural()
    out={}
    genies={}
    chain={}
    for b in buyers:
        modes={}
        table={}
        stats=Counter()
        for t in m.read(root,'buy-'+b):
            model,h=m.device(t['g'],t['k'])
            if model[0]<2:
                continue
            goals=m.goals(t['g'])
            x=np.array(t['x'])
            y=np.asarray(t['y'],dtype='u1')^h
            check(np.array_equal(m.simulate(model,x),y),'clean tape')
            if b in ('star','spread'):
                check(modes.setdefault(t['g'],t['sha'])==t['sha'],'policy alias')
            tag=str(t['g'])+'/'+t['k']
            table[tag]={}
            if b in ('chain','balanced'):
                orders=np.array([np.bincount(w,minlength=64) for w in x[2:]])
                occurrences=orders.sum(0)
                exposures=(orders>0).sum(0)
                first=next(i for i,z in enumerate(t['events'],1)
                           if (z['work'].get('forecast') or {}).get('confirmed'))
                least=int(exposures.argmin())
                table[tag]['exposure']=dict(first=first,key=least,
                    orders=[int(exposures.min()),int(exposures.max())],
                    occurrences=[int(occurrences.min()),int(occurrences.max())],
                    least_orders=(np.flatnonzero(orders[:,least])+3).tolist())
            for n in (16,32):
                d=local(model,x[:n],y[:n],goals)
                if b in ('star','spread'):
                    check(d['span']==64 and d['frame']=='11111111','restored reference')
                    check(d['unseen']==(0 if b=='spread' else 50-n),'coverage')
                table[tag][str(n)]=d
                stats[f'single_local_{n}']+=int(sum(d['counts'])==1)
                stats[f'unique_frame_{n}']+=int(d['frame'].count('1')==1)
                stats[f'min_support_{n}']+=sum(d['counts'])
                stats[f'cross_law_{n}']+=int((any(d['counts'][1:]) if model[0]==2 else d['counts'][0])>0)
            if b=='chain':
                absent=sorted(set(m.KEYS)-set(x[2:].ravel()))
                check(absent==[0,1],'chain reach')
                pair=np.array([model[1],model[1]])
                pair[1,:2]=pair[1,1::-1]
                out0,out1=m.signals(model[0],pair[:,goals])
                chain[tag]=[int(np.count_nonzero(out0!=out1)),int(goals.size*2)]
            if b=='star' and model[0]==2:
                p=np.asarray(model[1],dtype='u1')
                entry=dict(graph=vote(p[None,:],goals))
                for n in (16,32):
                    unseen=sorted(set(m.KEYS)-set(x[:n].ravel()))
                    entry[str(n)]=pairs_genie(p,goals,unseen)
                genies[str(t['g'])]=entry
        out[b]=dict(table=table,stats=stats)
    return dict(structure=info,buyers=out,conditional=genies,chain=chain)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=ap.parse_args()
    print(m.pack(summarize(args.root,args.buyers)).decode())
