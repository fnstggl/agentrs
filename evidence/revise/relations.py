"""Discover reliable input transformations, estimate reliability from experience.
Training samples come from unrelated, small black-box interventions. The map
family (signed coordinate relabellings) is a supplied bias. The identifying
transformations, their signs and which cells they predict are not supplied.
"""
import numpy as np
from functools import lru_cache
from itertools import permutations
from .discovery import Network,Space,practice,cube, candidate, export
from .program import factor,rebind

@lru_cache(None)
def maps(k):
    b=np.arange(1<<k)
    x=((b[:,None]>>np.arange(k))&1)
    m=np.concatenate([(x[:,p]@(1<<np.arange(k)))[None,:]^b[:,None]
                      for p in permutations(range(k))])
    # type-independent description of each hypothesized transformation
    return m, np.array([(row==b).mean() for row in m])

def features(z,k):
    """For each unobserved input i, estimate votes from transformations that
    send it to a measured input j. Include all signed permutations, not just
    those expected to be true. Count pairs containing known replies only."""
    m,fixed=maps(k)
    trans=z[m]
    counts=(abs(trans)*abs(z)).sum(1)
    agreement=(trans*z).sum(1)
    confidence=abs(agreement)/np.maximum(1,counts)
    missing=np.flatnonzero(z==0)
    votes=trans[:,missing]*np.sign(agreement[:,None])
    weights=np.stack([np.ones(len(m)),1-fixed, (fixed==0)*1.,
                      np.exp(.5*abs(agreement)), np.exp(2*(2*abs(agreement)-counts)),
                      (confidence==1)*np.sqrt(counts)])
    available=weights@abs(votes)
    signals=(weights@votes)/np.maximum(1,available)
    # A second competing explanation: smooth interpolation.
    inputs=np.arange(len(z))
    neighbors=[]
    for j in missing:
        d=np.array([int(n^j).bit_count() for n in inputs])
        neighbors.append([z.sum()/max(1,np.abs(z).sum())]+[
            z[d==r].sum()/max(1,abs(z[d==r]).sum()) for r in (1,2)])
    return np.column_stack([signals.T,np.asarray(neighbors),
          available.T/np.maximum(1,weights.sum(1))[None,:], np.full(len(missing),np.mean(z!=0))])

def train_relation(seed=318,N=1600):
    rng=np.random.default_rng(seed)
    records,ys=[],[]
    inputs=cube(8)
    spent=0
    for _ in range(N):
        y,_,_=practice(rng)
        # Probe a random 4-d face. No syntax, influential input indices, or
        # evaluation replies used to select the face.
        s=rng.choice(8,4,False)
        ids=(cube(4).astype(int)@(1<<s)) | (int(rng.integers(256))&~int((1<<s).sum()))
        truth=2*y[ids].astype(float)-1
        spent+=len(ids)
        z=truth.copy()
        z[rng.choice(len(z),int(rng.integers(1,9)),False)]=0
        records.append(features(z,4))
        ys.append(truth[z==0])
    F,T=np.vstack(records),np.concatenate(ys)
    model=Network(F,T,seed,epochs=40)
    control=Network(F,rng.permutation(T),seed,epochs=40)
    return model,control,dict(practice=N,interactions=spent,targets=len(T),
                             first_loss=model.curve[0],last_loss=model.curve[-1])

def infer(F,model):
    if model is None: return F[:,4]
    inv=F.copy()
    inv[:,:9]*=-1
    return (model(F)-model(inv))/2

def change(s,ids,y,res,network):
    rows,out,score,_,_=res
    j=int(rows[score.argmax()])
    cols=s.cols[j]
    k=len(cols)
    sig=s.sig[j,ids]
    z=np.zeros(1<<k)
    z[sig]=2*np.asarray(y,dtype=float)-1
    miss=np.flatnonzero(z==0)
    if len(miss):
        F=features(z,k)
        pred=infer(F,network)
        z[miss]=np.where(pred==0,2.*out[score.argmax(),miss]-1,np.sign(pred))
    return rebind(factor(z>0,k),cols)
