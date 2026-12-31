"""Two minimum-loss projections of the conventional carousel search stream."""
import numpy as np

from carousel import search
from carousel.records import digest, require


def _project(val, losses, logmode):
    """Row zero is a choice only. Rows 1: are three equal-sized particle groups."""
    n=(len(val)-1)//3
    require(n>0 and len(val)==3*n+1 and len(losses)==len(val) and
            losses[0]==min(losses),'minimum')
    eligible=np.flatnonzero(losses==losses[0])
    hits=(losses[1:]==losses[0]).reshape(3,n)
    frequency=hits.sum(axis=1)
    particles=val[1:].reshape(3,n,-1)
    index=np.arange(val.shape[1])
    def first_best(scores,choices):
        return int(choices[np.argmax(np.round(scores[choices],12))])

    # Same normalization and reduction order as the original forecast.
    weight=np.exp(logmode-logmode.max())
    weight/=weight.sum()
    counts=np.stack([(particles==r).sum(1) for r in range(7)])
    prob=(counts*weight[None,:,None]).sum(1)/n
    original=prob[val,index].sum(1)
    j=int(np.argmax(np.round(original,12)))
    old=dict(choice=j,agreement=float(original[j]),mode=weight.tolist(),
             synthetic=digest(val.tobytes()),values=digest(original.tobytes()))
    i=first_best(original,eligible)

    # Preserve copy multiplicity. Condition the whole measure, not each law.
    live=frequency>0
    if live.any():
        w=np.zeros(3)
        w[live]=np.exp(logmode[live]-logmode[live].max())
        w/=np.dot(w,frequency)
        chosen=np.stack([((particles==r)&hits[:,:,None]).sum(1) for r in range(7)])
        posterior=(chosen*w[None,:,None]).sum(1)
        mass=(w*frequency).tolist()
    else:
        # The retained overall minimum is the sole possible decision.
        posterior=(np.arange(7)[:,None]==val[0]).astype(float)
        mass=None
    restricted=posterior[val,index].sum(1)
    k=first_best(restricted,eligible)
    detail=dict(restricted_index=i,conditioned_index=k,retained=frequency.tolist(),
        paid_loss=digest(losses.tobytes()),restricted_agreement=float(original[i]),
        conditioned_agreement=float(restricted[k]),conditioned_mode=mass,
        conditioned_values=digest(restricted.tobytes()),
        candidates=len(val),comparisons=2*len(eligible),synthetic_paths=int(val.size))
    return i,k,old,detail


def solve(x,y):
    """Fit from the given prefix. Return restricted graph and both decisions' bill."""
    require(len(x) in (16,32),'deadline')
    orders,values,minimum,info=search.start(x,y)
    if info['direct']:
        item=search.model(minimum)
        return item,dict(info,minimum=item,conditioned=item,paid_paths=len(x),synthetic_paths=0)

    # Replay search.solve with the original kernels, proposals and random draws.
    # Retain terminal losses without evaluating any extra candidate on the tape.
    generator=np.random.default_rng([401107,len(x)])
    best=info['base']
    seals=[]
    def rate(pool):
        nonlocal best,minimum
        losses=search.loss(pool,orders,values)
        seals.append(digest(pool.tobytes()+losses.tobytes()))
        j=np.argmin(losses)
        if losses[j]<best:
            minimum=pool[j].copy()
            best=int(losses[j])
        return losses

    size=256
    pool=search.bank(generator,size)
    losses=rate(pool)
    stages=[]
    logmode=np.zeros(3)
    for step,delta in zip((.25,.5,1,2,4,8,16),(.25,.25,.5,1,2,4,8),strict=True):
        idx,increment=search.resample(generator,losses,delta,size)
        pool,losses=pool[idx],losses[idx]
        logmode+=increment
        accepted=np.zeros(3,dtype=np.int32)
        for j in range(12):
            alternative=search.mutate(generator,pool,j>=10)
            err=rate(alternative)
            accept=np.log(generator.random(3*size))<(.25*step)*(losses-err)
            accepted+=accept.reshape(3,size).sum(1).astype(np.int32)
            losses[accept]=err[accept]
            pool[accept]=alternative[accept]
        stages.append(dict(beta=float(step),accepted=accepted.tolist(),
            minima=losses.reshape(3,size).min(1).tolist(),
            distinct=[len(np.unique(b,axis=0)) for b in np.split(pool,3)],
            weights=logmode.tolist()))
    rate(search.bank(generator,1280))
    candidates=np.vstack((minimum,pool))
    all_losses=np.concatenate((np.array([best],np.int32),losses))
    predictions=np.concatenate([search.simulate(candidates,w) for w in search.scenarios()],1)
    i,k,old,detail=_project(predictions,all_losses,logmode)
    proposed=(len(seals)-1)*len(pool)+3*1280
    require(proposed==69120,'stream')
    result=dict(info,n=proposed,best=best,minimum=search.model(minimum),
        final=digest(pool.tobytes()),trace=digest(''.join(seals).encode()),
        steps=stages,forecast=old,conditioned=search.model(candidates[k]),
        paid_paths=(proposed+1)*len(x),**detail)
    return search.model(candidates[i]),result
