"""Extend compatible partial repairs. The public inputs contain no recipient identifier."""
from functools import lru_cache
import numpy as np
from .patch_editor import Tasks,Programs,walk,measure,checked,utility
from .patch_search import initial
from .graph import check


@lru_cache(None)
def public_queries():
    return np.random.default_rng(915863).integers(0,4,size=(96,9),dtype=np.int16)


def variants(base,record,rows):
    # No supervision from the hidden table or selection of the true route.
    # Reconstruct the actual saved proposals before making any changes.
    seed=[record['selected']]+[a for a in record['memory'] if a!=record['selected']]
    original,scripts=initial(base,seed)
    parents=original.take(np.arange(1,len(scripts)))
    task=Tasks.pack(rows)
    m=measure(parents,task)
    # Retain the selected proposal. Drop conflicting alternates.
    keep=(m.loss==0)
    keep[0]=True
    parents=parents.take(keep)
    seed=[z for z,ok in zip(seed,keep) if ok]
    d=parents.table.shape[1]
    valid=(parents.count[:,None]>np.arange(d))
    editable=np.logical_and(~parents.edited,valid[:,:,None])
    editable&=(parents.edited.sum((1,2))<3)[:,None,None]
    # Preserve the supplied unchanged/relabel path. An unobserved change
    # from the starting machine needs its own information experiment.
    editable&=(parents.edited.sum((1,2))>0)[:,None,None]
    p,u,a,v=np.nonzero(editable[:,:,:,None]&valid[:,None,None,:]&
                       (parents.table[:,:,:,None]!=np.arange(d)))
    ids=np.r_[np.arange(len(seed)),p]
    all_programs=parents.take(ids)
    ii=np.arange(len(seed),len(ids))
    all_programs.table[ii,u,a]=v
    all_programs.edited[ii,u,a]=True
    stats=measure(all_programs,task)
    # Select only improvements that preserve measured consistency or the
    # original retained programs. A script yielding the same table gets
    # no further vote.
    ok=(stats.loss==0)
    ok[:len(seed)]=True
    chosen=np.flatnonzero(ok)
    tables=all_programs.table[chosen].reshape(len(chosen),-1)
    ix=chosen[np.sort(np.unique(tables,axis=0,return_index=True)[1])]
    active=all_programs.take(ix)
    paths=[]
    for j in ix:
        z=seed[ids[j]]
        if j>=len(seed):
            l=j-len(seed)
            z=z+[['edge',int(u[l]),int(a[l]),int(v[l]),'end']]
        paths.append(z)
    check(paths[0]==record['selected'])
    bill=dict(seed=len(seed),tested=len(ids),kept=len(ix),silent=int((ix>=len(seed)).sum()),
         steps=(len(ids)+len(keep))*task.x.size+(len(ix)+1)*96*9)
    return active,paths,stats.head[ix],stats.visits[ix],bill


def describe(base,bank,head,visits,parent_count):
    x=public_queries()
    root=Programs.start(base)
    path=walk(bank,x)[:,:,-1]
    original=walk(root,x)[0,:,-1]
    n,d=bank.lamp.shape
    i=np.arange(n)
    base_pred=root.lamp[0,original]
    pred=head[i[:,None],path]
    freq=np.stack([(pred==c).mean(0) for c in range(4)])
    agreement=freq[pred,np.arange(len(x))].mean(1)
    changed=(pred!=base_pred)
    added=(bank.count==d)
    incident=bank.edited
    ends=bank.table
    incoming=((ends==d-1)&incident).sum((1,2))
    outgoing=incident[:,-1].sum(1)
    active=np.arange(d)<bank.count[:,None]
    occupied=(visits>0)&active
    def log(z):
        return np.log1p(z)/5
    same=bank.lamp==head
    # The columns describe induced structure, without numeric state names.
    f=[i==0,i<parent_count,added,log(incident.sum((1,2))),log(incoming),log(outgoing),
       log((incident.any(2)).sum(1)),log((incident.any(1)).sum(1)),
       log((incident&(np.arange(d)[None,:,None]==ends)).sum((1,2))),
       log(((visits==0)&active).sum(1)),log(visits[:,-1]),
       log((visits*incident.any(2)).sum(1)),log((visits**2).sum(1)),
       log(((~same)&occupied).sum(1)),log(((~same)&active).sum(1)),
       (path==d-1).mean(1),changed.mean(1),(pred==pred[:1]).mean(1),
       agreement,(pred==bank.lamp[i[:,None],path]).mean(1),
       (pred[:,None]==pred[:parent_count][None,:]).mean((1,2)),
       log(np.bincount(pred.ravel(),minlength=4)[pred].mean(1)/len(pred))]
    return np.stack(f,1).astype(np.float32)


def propose(base,record,rows):
    bank,paths,head,visits,bill=variants(base,record,rows)
    f=describe(base,bank,head,visits,bill['seed'])
    check(f.shape==(len(paths),22) and np.isfinite(f).all())
    return bank,paths,head,bill,f
