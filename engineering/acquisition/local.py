"""Separate uncertainty about which features matter from local exceptions.
Exact finite sums under an independent cell-redraw model. The test host changes
group membership by permutation, so the learner's change model is approximate.
"""
from binding import address, CELLS, CLASSES, NOISE, N, FORWARD, REVERSE, softmax
from binding_run import sample
from abstraction import discover, patterns, lse
from study import scores
import numpy as np
import time, sys, json
from pathlib import Path

RATE=np.array([0., .125, .375, .75, 1.])
PREFIX=[0,1,2,4,8,16,32]

def infer(x, y, group, queries=None):
    """Return log marginal likelihoods and predictions, one per candidate rate.

    Each group has an unknown label. A cell either inherits it, or draws
    its own label once. Repeated observations have independent sensor noise.
    """
    cells=address(x).T
    count=np.bincount(((np.arange(N)[:,None]*CELLS+cells)*CLASSES+y).ravel(),
                      minlength=N*CELLS*CLASSES).reshape(N,CELLS,CLASSES)
    eps=NOISE/CLASSES
    log=np.log((1.-NOISE+eps)/eps)*count
    mx=log.max(-1,keepdims=True)
    like=np.exp(log-mx)
    rate=RATE[:,None,None,None]
    local=(1.-rate)*like+rate*like.mean(-1,keepdims=True)
    link=np.eye(group.max()+1)[group]
    g=np.einsum('rncj,cg->rngj',np.log(local),link)
    score=(lse(g)-np.log(CLASSES)).sum(2)+mx.sum((1,2))
    evidence=lse(score)-np.log(N)+len(y)*np.log(eps)
    if queries is None: return evidence
    # Remove this cell's evidence, then assign its own label conditionally.
    rest=softmax(g[:,:,group,:]-np.log(local))
    post=like*((1.-rate)*rest+rate/CLASSES)
    post/=post.sum(-1,keepdims=True)
    take=post[:,np.arange(N),address(queries)]
    pred=np.einsum('rn,rqnj->rqj',softmax(score),take)
    return evidence,(1.-NOISE)*pred+eps

def worlds(seed,n):
    r=np.random.default_rng(seed)
    order=r.permutation(len(FORWARD))
    both=lambda idx:np.r_[FORWARD[idx],REVERSE[idx]]
    start=both(order[:18])
    end=both(order[18:])
    latent=r.permutation(np.arange(CELLS)%8)
    names=patterns(r,64+16+n)
    train=sample(r,64,start,names[:64,latent],32)[:2]
    parts=np.tile(latent,(n+16,1))
    exception=parts.copy()
    for row in exception:
        indices=[r.choice(np.flatnonzero(row==j)) for j in r.choice(8,4,replace=False)]
        row[indices]=np.roll(row[indices],1)
    replaced=r.permuted(parts,axis=1)
    data={}
    for name,assign in [('intact',parts),('partial',exception),('replaced',replaced)]:
        rng=np.random.default_rng(seed+78353)
        table=np.take_along_axis(names[64:],assign,1)
        practice=sample(rng,16,start,table[:16],16)
        target=sample(rng,n,end,table[16:],80)
        data[name]=(practice,target)
    return train,data

def run(seed,n=32,primary=False):
    t=time.process_time()
    train,data=worlds(seed,n)
    group,_=discover(*train)
    record={'seed':seed,'fit_cpu':time.process_time()-t,'sets':{}}
    for name,((a,b,_),(X,Y,_)) in data.items():
        t0=time.process_time()
        log_prior=sum(infer(x,y,group) for x,y in zip(a,b))
        cpu=time.process_time()-t0
        rows=[]
        for x,y in zip(X,Y):
            curve=[]
            for k in PREFIX:
                log,p=infer(x[:k],y[:k],group,x[32:])
                binary=softmax(log[[0,-1]])@p[[0,-1]].reshape(2,-1)
                preds=[p[0],p[-1],binary.reshape(p[0].shape),
                       np.einsum('r,rqj->qj',softmax(log),p),
                       np.einsum('r,rqj->qj',softmax(log_prior+log),p)]
                if not primary: preds.extend(p[1:-1])
                curve.append([scores(q,y[32:]) for q in preds])
            rows.append(curve)
        record['sets'][name]={'avg':np.mean(rows,0).tolist(),'extra_cpu':cpu,
                              'prior':softmax(log_prior).tolist()}
        print(seed,name,np.round(np.mean(rows,0)[5,:,0],4),flush=True)
    record['cpu']=time.process_time()-t
    return record

if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(run(int(sys.argv[1]),primary='--primary' in sys.argv))+'\n')
