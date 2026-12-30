"""Learned completion and selection of new computations from public bit experiments.

A state is a set of distinctions among histories. Each candidate separates
histories using a different set of sensors. Contradictory answers in the
same cell rule it out. A fitted model extrapolates unmeasured cells, a
second learns which extrapolations worked on later probes. The surviving
distinctions are compiled into ordinary gates, not stored as answer arrays.
"""
import numpy as np
from itertools import combinations
from functools import lru_cache
from .program import factor, rebind, value, leaves

def cube(d):
    return ((np.arange(2**d)[:,None]>>np.arange(d-1,-1,-1))&1).astype('uint8')

@lru_cache(None)
def coordinates(d):
    return tuple(s for k in range(1,min(d,4)+1) for s in combinations(range(d),k))

class Space:
    def __init__(self,X):
        self.X=X
        self.cols=coordinates(X.shape[1])
        self.k=np.array([len(s) for s in self.cols])
        self.sig=np.stack([X[:,s]@(1<<np.arange(len(s))) for s in self.cols]).astype('uint8')
        self.valid=np.arange(16)[None,:]<(1<<self.k[:,None])
        self.n=len(X)
        self.checks=0
        self.proposals=0

    def bank(self,ids,y):
        # Identical projected histories, opposite labels = inescapable collision.
        ids=np.asarray(ids)
        y=np.asarray(y)
        self.checks+=len(ids)*len(self.k)
        ind=self.sig[:,ids]+(16*np.arange(len(self.k)))[:,None]
        counts=np.bincount((ind*2+y).ravel(),minlength=32*len(self.k)).reshape(-1,16,2)
        misses=counts.min(2).sum(1)
        rows=np.flatnonzero(misses==misses.min())
        self.proposals+=len(rows)
        return rows,counts[rows],misses

# Hidden features fit by backprop on actual measured outcomes. No target
# programs, latent support sets, category IDs or truth-table IDs enter.
class Network:
    def __init__(self,X,y,seed,epochs=16):
        from sklearn.neural_network import MLPRegressor
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        self.mean=X.mean(0)
        self.scale=np.maximum(.025,X.std(0))
        net=MLPRegressor(hidden_layer_sizes=(128,32),activation='tanh',
              solver='adam',batch_size=min(512,len(y)),max_iter=epochs,
              random_state=seed,learning_rate_init=.003,tol=0,n_iter_no_change=epochs+1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",ConvergenceWarning)
            net.fit((X-self.mean)/self.scale,y)
        self.layers=list(zip(net.coefs_,net.intercepts_))
        self.curve=list(map(float,net.loss_curve_))
    def __call__(self,X):
        h=(X-self.mean)/self.scale
        for w,b in self.layers[:-1]:
            h=np.tanh(h@w+b)
        w,b=self.layers[-1]
        return (h@w+b).ravel()

dist=np.array([[int(i^j).bit_count() for j in range(16)] for i in range(16)])
adj=(dist==1).astype(float)
def descriptors(space,rows,C):
    k=space.k[rows]
    valid=space.valid[rows]
    known=(C.sum(2)>0)
    signed=np.sign(C[:,:,1]-C[:,:,0]).astype(float)
    # One message per distance shell. No absolute column or output-class identity.
    n=known.sum(1)
    count=2.**k
    D=np.stack([np.broadcast_to(f[:,None],signed.shape) for f in
        (k/4,n/count,signed.sum(1)/n)],axis=-1)
    features=[D]
    for r in range(1,5):
        shell=(dist==r).astype(float)
        features.extend([(signed@shell)[:,:,None]/4,(known@shell)[:,:,None]/4])
    return np.concatenate(features,axis=2),known,signed,valid

def filled(space,rows,C,model):
    F,known,signed,valid=descriptors(space,rows,C)
    holes=valid&~known
    z=signed.copy()
    if np.any(holes):
        # Average opposite encodings to prevent sensitivity to label polarity.
        tmp=F[holes]
        neg=tmp.copy()
        neg[:,[2,3,5,7,9]]*=-1
        if model is None:
            pred=tmp[:,3]/np.maximum(tmp[:,4],.25)
        else:
            pred=(model(tmp)-model(neg))/2
        z[holes]=np.clip(pred,-1,1)
    k=space.k[rows]
    total=2.**k
    ties=(z==0)&valid
    # Orientation of a zero-confidence completion is a public observed label.
    orient=np.where(signed.sum(1)<0,-1,1)
    z[ties]=np.broadcast_to(orient[:,None],z.shape)[ties]*1e-8
    out=(z>0).astype('uint8')
    degree=known@adj
    edge_count=(degree*known).sum(1)
    agree=(signed*(signed@adj)).sum(1)
    # Observed-bucket purity, occupancy, influence and geometry of the completion.
    h=(2*out.astype(float)-1)*valid
    ratings=np.column_stack([k/4,known.sum(1)/total, (C.sum(2)>1).sum(1)/total,
        np.abs(z).sum(1)/total, abs(h.sum(1))/total, (h*(h@adj)).sum(1)/total/k,
        edge_count/total/k,agree/np.maximum(1,edge_count),np.abs(signed.sum(1))/total,
        C.sum((1,2))/32, np.abs(z).sum(1)-known.sum(1)])
    return out,ratings,z

def candidate(space,ids,y,model=None):
    rows,C,errors=space.bank(ids,y)
    out,F,z=filled(space,rows,C,model[0] if model else None)
    if model:
        score=model[1](F)
    else:
        score=1-.08*space.k[rows]+.01*F[:,1]
    return rows,out,score,z,errors

def practice(rng):
    # Practice consists of interactions on independent, small compositional
    # devices. No four-input mechanisms, rewiring templates or target programs.
    X=cube(8)
    s=rng.choice(8,size=int(rng.choice([1,2,3],p=[.12,.28,.60])),replace=False)
    y=X[:,s[0]]^rng.integers(2,dtype='uint8')
    for j in s[1:]:
        v=X[:,j]^rng.integers(2,dtype='uint8')
        y=(np.bitwise_and,np.bitwise_or,np.bitwise_xor)[rng.integers(3)](y,v)
    y=y^rng.integers(2,dtype='uint8')
    m=int(rng.integers(8,32))
    order=rng.permutation(len(X))
    if rng.integers(2):
        start=np.array([1<<j for j in rng.permutation(8)])
        order=np.r_[start,order[~np.isin(order,start)]]
    return y,order[:m],order[m:m+32]

def samples(space,rng,N,net):
    data,targets=[],[]
    interactions=0
    for _ in range(N):
        y,ids,q=practice(rng)
        interactions+=len(ids)+len(q)
        rows,C,_=space.bank(ids,y[ids])
        keep=rng.choice(len(rows),min(32,len(rows)),replace=False)
        rows,C=rows[keep],C[keep]
        sig=space.sig[rows][:,q]
        if net is None:
            F,known,_,_=descriptors(space,rows,C)
            i,j=np.where(~known[np.arange(len(rows))[:,None],sig])
            if len(i):
                data.append(F[i,sig[i,j]])
                targets.append(2.*y[q[j]]-1.)
        else:
            out,F,_=filled(space,rows,C,net)
            data.append(F)
            targets.append((out[np.arange(len(rows))[:,None],sig]==y[q]).mean(1))
    return np.vstack(data),np.concatenate(targets),interactions

def train(seed=41,N=600,shuffled=False):
    rng=np.random.default_rng(seed)
    space=Space(cube(8))
    receipt=dict(seed=seed,worlds=2*N,purchases=0,fit_rows=[],loss=[])
    nets=[]
    for i in range(2):
        X,y,n=samples(space,rng,N,nets[0] if nets else None)
        if shuffled:
            y=np.random.default_rng(seed+300+i).permutation(y)
        net=Network(X,y,seed+i)
        nets.append(net)
        receipt['purchases']+=n
        receipt['fit_rows'].append(len(y))
        receipt['loss'].append([net.curve[0],net.curve[-1]])
    return tuple(nets),receipt

def export(space, result, index=None):
    rows,out,score,_,_=result
    i=int(score.argmax()) if index is None else int(index)
    cols=space.cols[rows[i]]
    bits=out[i,:1<<len(cols)]
    tree=rebind(factor(bits,len(cols)),cols)
    if not np.array_equal(value(tree,space.X),bits[space.sig[rows[i]]]):
        raise ValueError('compiler violated completion')
    return tree

def forecast(space,result,*,legacy=False):
    rows,out,score,z,misses=result
    p=(1+z[np.arange(len(rows))[:,None],space.sig[rows]])/2
    if not legacy:
        # Exactly equal forecasts get one vote. Equal classes have no order.
        packed=np.ascontiguousarray(p)
        _,idx,inverse=np.unique(packed.view('V'+str(packed.strides[0])).ravel(),
                                 return_index=True,return_inverse=True)
        top=np.full(len(idx),-np.inf)
        np.maximum.at(top,inverse,score)
        p,score=p[idx],top
    w=np.exp(np.clip((score-score.max())*30,-45,0))
    w/=w.sum()
    mean=w@p
    variance=w@(p*p)-mean**2
    return mean,variance

def pick(space,result,ids,alternative=False,*,legacy=False):
    p,var=forecast(space,result,legacy=legacy)
    objective=(p*(1-p) if alternative else var)
    objective[ids]=-1.
    j=int(np.argmax(objective))
    return j,float(p[j])
