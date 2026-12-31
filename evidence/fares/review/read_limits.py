"""Retrospective paid aliases and local swaps, examiner analysis only."""
from collections import defaultdict
import argparse
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
if __package__:
    from .read_world import HERE,DEFAULT,archive,clean,goals,labels,require,sha,witness,world
    from .read import capacity
else:
    from read_world import HERE,DEFAULT,archive,clean,goals,labels,require,sha,witness,world
    from read import capacity


@lru_cache(None)
def mappings(g,k):
    s,h=world(g,k)
    tag=labels(s)
    i,j=np.where(np.triu(tag[:,None]!=tag,1))
    require(len(i)==216)
    members=np.tile(tag,(218,1))
    a=np.arange(2,len(members))
    members[a,i],members[a,j]=tag[j],tag[i]
    extend=np.full(len(members),s[0]==3)
    extend[1]=not extend[0]
    return s,h,members,extend,np.column_stack((i,j))


def batch(g,k,x):
    s,_,rows,renew,_=mappings(g,k)
    u=np.asarray(x,dtype='i8')
    m,n=len(rows),len(u)
    rem=np.zeros((m,n,4),'i1')
    bill=np.zeros((m,n),'i8')
    ix=np.arange(m)[:,None],np.arange(n)[None,:]
    for q in u.T:
        groups=rows[:,q//4]
        d=(q%4+1).astype('i1')
        rem-=d[None,:,None]
        v=(*ix,groups)
        buy=rem[v]<0
        bill+=buy
        rem[v]=np.where(buy|renew[:,None],3,rem[v])
    require(np.array_equal(bill[0],clean(s,x)))
    require(np.array_equal(bill[1],clean([5-s[0],0,s[2]],x)))
    return bill


@lru_cache(None)
def panel(g,k):
    streams=goals(g)
    y=np.hstack([batch(g,k,x) for x in streams])
    old=np.hstack([clean(DEFAULT,x)for x in streams])
    miss=np.abs(y-y[0])
    hits=(4-np.minimum(4,miss)).sum(1)
    gain=[capacity(old,y[0]),capacity(y[1],y[0]),int(hits[1]),int(hits[2:].min()),int(hits[2:].max())]
    return hits,gain


def short_pairs(x):
    route=x//4
    times=np.cumsum(x%4+1,axis=1)
    gap=times[:,:,None]-times[:,None,:]
    i,j,k=np.nonzero((gap>0)&(gap<=3))
    edge=np.zeros((24,24),bool)
    edge[route[i,j],route[i,k]]=True
    return np.triu(edge|edge.T,1)


def census(t,n,table):
    g,k=t['g'],t['k']
    s,sign,rows,renew,pairs=mappings(g,k)
    y=np.asarray(t['y'][:n])
    x=np.asarray(t['x'][:n])
    require(np.all(y*sign>=0))
    bank=table[:,:n]
    same=(bank==bank[0]).all(1)
    # On this channel positive and negative prices have disjoint nonzero support.
    # In either orientation a match has probability .90, each other residue .0125.
    mismatch=(bank!=np.abs(y)).sum(1)
    costs=np.minimum(4,np.abs(bank[:,:,None]*np.array([1,-1])-y[:,None])).sum(1)
    prof=costs.min(1)
    tie=costs[:,0]==costs[:,1]
    hits,_=panel(g,k)
    aliased=np.flatnonzero(same[2:])+2
    missing=np.setdiff1d(np.arange(24),x//4)
    absent=np.setdiff1d(np.arange(4),rows[0,x//4])
    subgroup=np.unique(rows[0,x//4],return_counts=True)[1]
    # A close pair can only matter if its two ends are on the same ticket.
    edges=short_pairs(x)
    i,j=np.where(edges)
    together=rows[:,i]==rows[:,j]
    unseen=np.array([tag not in rows[0,i[together[0]]]for tag in range(4)])
    close=edges&(rows[0,:,None]==rows[0])
    guaranteed=np.all(together==together[0],axis=1)
    guaranteed[1]=False
    require(np.all(same[guaranteed]))
    # Otherwise two changed per-boarding charges can still cancel in the total.
    exposed=np.unique(pairs[~same[2:]])
    hidden=np.setdiff1d(np.arange(24),exposed)
    counts=dict(cases=1,missing_routes=len(missing),missing_groups=len(absent),
                route_gap=int(bool(len(missing))),group_gap=int(bool(len(absent))),
                min_group_visits=int(subgroup.min())if not len(absent)else 0,
                unexposed_to_single_swap=len(hidden),short_pairs=len(i),short_same=int(close.sum()),
                no_close_same_route=int((~(close|close.T).any(axis=0)).sum()),
                no_close_same_group=int(unseen.sum()),forced_alias=int(guaranteed[2:].sum()),
                no_sign_evidence=int(not np.any(y)),ties=int(tie.sum()),
                wrong_sign=int((np.where(costs[:,0]<=costs[:,1],1,-1)!=sign).sum()),
                clean_pairs=len(aliased),clean_cases=int(len(aliased)>0),
                clean_fresh_changed=int((hits[aliased]<2048).sum()),
                clean_other_law=int(same[1]),best_other_law=int(mismatch[1]<=mismatch[0]))
    for key,col in (('channel',mismatch),('capped',prof)):
        for label,op in [('better',np.less),('equal',np.equal)]:
            z=op(col[2:],col[0])
            counts[key+'_'+label+'_cases']=int(z.any())
            counts[key+'_'+label+'_swaps']=int(z.sum())
    example=None
    if len(aliased):
        u=int(aliased[hits[aliased].argmin()])
        v=[s[0],0,sorted(np.flatnonzero(rows[u]==i).tolist()for i in range(4))]
        require(np.array_equal(clean(v,x),bank[0]))
        separator=witness(s,v)
        require(separator)
        example=dict(g=g,pair=pairs[u-2].tolist(),prefix=sha([t['x'][:n],t['y'][:n]]),
                     channel=int(mismatch[u]),capped=int(prof[u]),hits=int(hits[u]),
                     separator=separator+[3]*(8-len(separator)))
    receipt=sha([same.tolist(),mismatch.tolist(),costs.tolist(),hits.tolist()])
    return counts,example,receipt


def audit(root,buyers):
    report={}
    gains=defaultdict(list)
    for buyer in buyers:
        statistics=defaultdict(lambda:defaultdict(int))
        examples={}
        entries=[]
        for t in archive(root,'buy-'+buyer):
            g,k=t['g'],t['k']
            if k not in ('Issue','Extend'):continue
            m=batch(g,k,t['x'])
            if buyer==buyers[0]:gains[k].append(panel(g,k)[1])
            for n in (16,32):
                key=k+' '+str(n)
                counts,example,stamp=census(t,n,m)
                for f,z in counts.items():statistics[key][f]+=z
                if example and (key not in examples or example['hits']<examples[key]['hits']):
                    examples[key]=example
                entries.append([t['sha'],n,stamp])
        report[buyer]=dict(stats=statistics,examples=examples,digest=sha(entries))
    return dict(buyers=report,ceilings={k:(np.mean(v,axis=0)/2048).tolist()for k,v in gains.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.buyers),sort_keys=True,separators=(',',':')))
