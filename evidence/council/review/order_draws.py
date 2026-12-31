"""Independent opportunity check. No held worlds, fits, or queried installations."""
import json
from itertools import product
from math import sqrt,log
from collections import Counter
import numpy as np

N=131072
BATCH=1024
SEED=83594017
SCALE=sum((100-f-m)**2 for f,m in product((3,8,15),repeat=2))/90000


def outcomes(relation,words,appeal):
    n=len(relation)
    idx=np.arange(n)[:,None]
    leader=old=words[:,:,0]
    result=[]
    for c in words.transpose(2,0,1)[1:]:
        admit=relation[idx,c,leader]
        if appeal:
            admit=(admit|relation[idx,c,old])&(c!=leader)
        leader=np.where(admit,c,leader)
        old=c
        result.append(admit)
    return np.stack(result,axis=2).reshape(n,-1)


def empirical(target,candidate):
    # Free readout fitted to each pair of test streams, optimistically.
    n=target.shape[1]
    loss=0
    for mask in (candidate,~candidate):
        a=(mask&target).sum(axis=1)
        b=(mask&~target).sum(axis=1)
        loss=loss+a*b/np.maximum(a+b,1)
    return loss/n


def repeat_floor(target,repeated):
    # A transitive non-appealing policy must put every re-proposal in
    # the same bin, even if its ranking encodes knowledge of the goals.
    p=(repeated&target).sum(axis=1)
    q=(repeated&~target).sum(axis=1)
    return p*q/np.maximum(p+q,1)/target.shape[1]


def relations(rank):
    return rank[...,None]>rank[...,None,:]


def scores(values):
    # Break ties by larger role number.
    return relations(values*24+np.arange(24))


def main():
    rng=np.random.default_rng(SEED)
    totals=Counter()
    transitive=0
    for _ in range(N//BATCH):
        ids=np.arange(24,dtype=np.int16)
        # Only the positive roles occur on goals. Index them 0 through 23.
        priorities=rng.permuted(np.broadcast_to(ids,(BATCH,6,24)),axis=2)
        votes=relations(priorities)
        actual=votes[:,:3].sum(axis=1)>=2
        confidence=actual.sum(axis=2)
        transitive+=int((np.sort(confidence,axis=1)==ids).all(axis=1).sum())
        proxies={'rank_sum':scores(priorities[:,:3].sum(axis=1)),
                 'outdegree':scores(confidence),
                 'unrelated':votes[:,3:].sum(axis=1)>=2}
        six=rng.permuted(np.broadcast_to(ids,(BATCH,24)),axis=1)[:,:6]
        x=rng.integers(24,size=(BATCH,25))
        y=six[np.arange(BATCH)[:,None],rng.integers(6,size=(BATCH,25))]
        words=np.stack([x,y],axis=1)
        past=np.stack([(words[:,:,:i]==words[:,:,i:i+1]).any(axis=2)
                       for i in range(1,25)],axis=2).reshape(BATCH,-1)
        leader=outcomes(actual,words,False)
        for name,appeal in (('Leader',False),('Appeal',True)):
            target=outcomes(actual,words,appeal) if appeal else leader
            totals[name+'_any_single_no_appeals']+=float(repeat_floor(target,past).sum())
            if appeal:
                totals['Appeal_drop_appeals']+=float(empirical(target,leader).sum())
            voter=[]
            for i in range(3):
                candidate=outcomes(votes[:,i],words,appeal)
                if not appeal and (candidate&past).any():
                    raise ArithmeticError('repeat win')
                voter.append(empirical(target,candidate))
            totals[name+'_best_voter']+=float(np.minimum.reduce(voter).sum())
            for label,graph in proxies.items():
                result=outcomes(graph,words,appeal)
                totals[name+'_'+label]+=float(empirical(target,result).sum())
    radius=sqrt(log(2*(3+len(totals))/.05)/(2*N))
    print(json.dumps(dict(draws=N,seed=SEED,batch=BATCH,price_scale=SCALE,
        transitive=transitive,frequency=transitive/N,frequency_radius=radius,
        loss_radius=radius*SCALE/4,optimistic_loss={k:v*SCALE/N for k,v in totals.items()}),
        sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
