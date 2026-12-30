"""Conditional pair edits of incoming dependencies, using only public measurements."""
from itertools import combinations,product
from time import process_time
import numpy as np
from lab.graph import check
from work.route import canonical,digest
from .sim import BASE,DEST,FEED,WIDTH,forecast,losses,Trial,proposals

BUYERS=('fixed','passive','feedback')


def sha(x):
    return digest(canonical(x))


def alternatives(g):
    a=proposals(g)
    back=np.broadcast_to(g,(8,8,3)).copy()
    idx=np.arange(8)
    back[idx,idx]=BASE
    return np.concatenate([a,back])


def walk(trial):
    g=BASE.copy()
    v=float(trial.score([g])[0])
    origin=v
    history=[]
    library=g
    if v<1e6:
        return g,library,[g],dict(origin=v,steps=history,last=v,stop=True)
    for i in range(13):
        choices=alternatives(g)
        scores=trial.score(choices)
        best=int(scores.argmin())
        score=float(scores[best])
        history.append(dict(now=v,score=score,index=best,choice=choices[best].tolist(),
                   costs=digest(scores.astype('<f8').tobytes())))
        if score>=v or i==12:
            break
        v,g=score,choices[best]
        if i==0:
            library=g
    bank=[g]
    seen={g.tobytes()}
    for j in np.argsort(scores,kind='stable'):
        key=choices[j].tobytes()
        if key not in seen:
            seen.add(key)
            bank.append(choices[j])
        if len(bank)==32:
            break
    return g,library,bank,dict(origin=origin,steps=history,last=v,stop=False)


def pair_paths(g,edits):
    a=np.array(edits,dtype=np.int32)
    left,right=a[:,0],a[:,1]
    check(np.all(DEST[left]!=DEST[right]))
    nodes=np.broadcast_to(g,(len(a),8,3)).copy()
    for k in (left,right):
        nodes[np.arange(len(a)),DEST[k]]=FEED[k]
    return nodes


def slate(trial,g,width=4):
    # Every single arm is evaluated with the same base and cold offset.
    initial=float(trial.score([g])[0])
    one=proposals(g)
    costs=trial.score(one)
    order=np.argsort(costs.reshape(8,WIDTH),axis=1,kind='stable')
    tops=[[int(j*WIDTH+i) for i in ranked if not np.array_equal(g[j],FEED[j*WIDTH+i])][:width]
          for j,ranked in enumerate(order)]
    edits=np.array([k for a,b in combinations(tops,2) for k in product(a,b)])
    check(len(edits)==28*width*width)
    pair=pair_paths(g,edits)
    scores=trial.score(pair)
    i=int(scores.argmin())
    rescue=(scores<initial)&(costs[edits].min(1)>=initial)
    result=pair[i] if scores[i]<initial else g
    return result,dict(origin=initial,one=digest(costs.astype('<f8').tobytes()),
        options=tops,edits=sha(edits.tolist()),both=digest(scores.astype('<f8').tobytes()),
        n=len(scores),improve=int((scores<initial).sum()),rescue=int(rescue.sum()),
        best=i,chosen=bool(scores[i]<initial),loss=min(initial,float(scores[i])))


def opportunity(trial,g,info):
    # Diagnostic invoked after freezing. Later tapes do not enter selection.
    tops=info['options']
    edits=np.array([k for a,b in combinations(tops,2) for k in product(a,b)])
    check(sha(edits.tolist())==info['edits'])
    singles=np.unique(edits)
    idx=np.searchsorted(singles,edits)
    cases=np.concatenate([[g],proposals(g)[singles],pair_paths(g,edits)])
    pred=forecast(cases,trial.w,trial.u)
    # Unrounded mean negative squared prediction error on paid observations.
    utility=-((pred-trial.y)**2).mean(axis=(1,2))
    old=utility[0]
    alone=utility[1:1+len(singles)]
    both=utility[1+len(singles):]
    gain=both-old
    synergy=both-alone[idx].sum(1)+old
    j=info['best']
    return dict(gain=gain.tolist(),singles=alone.tolist(),old=float(old),
                interaction=synergy.tolist(),frames=int(len(cases)*trial.y.size),
                selected=float(gain[j]) if info['chosen'] else 0.,
                joint=int(((gain>0)&(alone[idx].max(1)<=old)).sum()),
                best=float(gain.max()))


def local(rows,w,noisy):
    tick=process_time()
    trial=Trial(rows,w,noisy)
    g,lib,bank,info=walk(trial)
    after,bill=slate(trial,g)
    graphs=dict(start=BASE.tolist(),library=lib.tolist(),greedy=g.tolist(),pair=after.tolist())
    return graphs,dict(walk=info,pair=bill,meter=dict(trial.meter),cpu=process_time()-tick)


def buy(w,noisy,start,fixed,menu,buyer,ask):
    tick=process_time()
    rows=[[x,ask(x)] for x in start]
    first=Trial(rows,w,noisy)
    g,lib,bank,log=walk(first)
    bank=np.asarray(bank)
    cum,known,_=first.score(bank,detail=True)
    residual=known-first.y
    commits=[]
    frames=0
    for i,offer in enumerate(menu):
        options=offer if buyer=='feedback' else [fixed[i] if buyer=='fixed' else offer[0]]
        pred=forecast(bank,w,options)
        frames+=pred.size
        gap=cum-cum.min()
        weights=np.exp(-gap/max(1.,float(np.median(gap))))
        weights/=weights.sum()
        mean=np.einsum('i,ijk->jk',weights,pred)
        scores=np.einsum('i,ijk->j',weights,(pred-mean)**2)
        j=int(scores.argmax())
        x=options[j]
        item=dict(options=sha(options),history=sha(rows),loss=cum.tolist(),
             weights=weights.tolist(),scores=scores.tolist(),pick=j,word=x,
             pred=digest(pred.astype('<i2').tobytes()))
        commits.append(dict(item,seal=sha(item)))
        y=ask(x)
        rows.append([x,y])
        residual=np.concatenate([residual,(pred[:,j:j+1,:]+y[0])-np.array(y[1:])],1)
        cum=losses(residual,noisy)
    return rows,dict(bank=bank.tolist(),walk=log,commits=commits,frames=frames,
                     cost=dict(first.meter),cpu=process_time()-tick)
