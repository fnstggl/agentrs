"""One executable per learned or fixed conditional writer. No goal imports."""
from functools import lru_cache
from itertools import product
import numpy as np
import torch

from lab.alias_writer import PAIRS, features, history, quantize
from lab.aliases import build
from work.route import require, canonical, digest
from . import pooled

PRIOR = 1695/4096
CUTS = {'cut':'cut','sham':'sham','restore':'intact'}


def prior(x,y):
    post = pooled.Posterior()
    forms = []
    for w,z in zip(x,y,strict=True):
        forms.append(pooled.form(w))
        post.update(forms[-1],z)
    k = int(max(range(4),key=post.ordermass.__getitem__))
    signs = [sum(b for b,(u,v,_,_) in zip(post.masses,post.groups) if k==u and v==j)
             for j in (0,1)]
    return post,k,int(signs[1]>signs[0]),forms,signs


def measurements(k,sign,forms,y):
    values = []
    for q,z in zip(forms,y,strict=True):
        n = q[2]
        for j in range(n):
            votes = [0.,0.]
            for idx in range(1<<n):
                bit = idx>>j&1
                other = idx.bit_count()-bit
                votes[bit] += ((q[k+1]>>idx)&1)*PRIOR**other*(1-PRIOR)**(n-1-other)
            d = votes[1]-votes[0]
            if d:
                values.append([q[5+j],int((2*(z^sign)-1)*np.sign(d)),d*d])
    return values


@lru_cache(1)
def moment_table():
    rules = pooled.rules()
    negs = ((rules>>12)^(rules&4095)).sum(axis=1,dtype='i4')
    signs = (1-2*((np.arange(4096)[:,None]>>np.arange(12))&1)).astype(float)
    terms,groups = np.unique(rules,return_inverse=True)
    groups = groups.reshape(rules.shape).astype('i4')
    atoms = np.zeros((660,66),float)
    for h,v in enumerate(terms.tolist()):
        for l,(i,j) in enumerate(PAIRS):
            if (v>>(12+i))&(v>>(12+j))&1:
                atoms[h,l] = (1 if v>>i&1 else -1)*(1 if v>>j&1 else -1)
    return negs,signs,groups,atoms


def average(weights):
    negs,s,groups,atoms = moment_table()
    blockers = np.bincount(negs,weights,minlength=4096)
    together = sum(np.bincount(t,weights,minlength=660) for t in groups.T)@atoms
    single = blockers@s
    prod = (s.T*blockers)@s
    diff = np.array([prod[i,j] for i,j in PAIRS])
    return np.r_[2*PRIOR-1,single*(686/4096),(8*together-diff)*(98/4096)]


def signal(post,k):
    err = post.errors[k-2]
    mass = 15.**(-np.arange(post.count+1,dtype=float))
    weights = (mass+mass[::-1]).take(err)
    return average(weights/weights.sum())


def moments(values):
    if not values:
        return torch.zeros((1,79,2)),np.array([-1.]+[0.]*78)
    v = torch.tensor(values,dtype=torch.float32)
    a = features(v[:,0].long())
    state = history(a[None],v[None,:,1],v[None,:,2])
    design = a.double().numpy()
    y,w = v[:,1].numpy(),v[:,2].numpy()
    penalty = np.diag([3.]+[24.]*12+[96.]*66)
    beta = np.linalg.solve(penalty+(design.T*w)@design,(design.T@(w*y))+np.r_[-.5,np.zeros(78)])
    return state,beta


def encode(k,coef,edit='intact'):
    return build(pooled.MODES[k],weights=coef if k>=2 else None,
                 edit=edit if k>=2 else 'intact').dump()


def scaled(beta,s):
    return np.clip(np.rint(s*beta),-80,80).astype(int).tolist()


@torch.no_grad()
def write(x,y,writers):
    post,k,sign,forms,signs = prior(x,y)
    values = measurements(k,sign,forms,y) if k>=2 else []
    state,beta = moments(values)
    mean = signal(post,k) if k>=2 else np.zeros(79)
    summary = torch.zeros_like(state)
    summary[:,0,0] = 30**.5
    summary[:,:,1] = torch.tensor(mean*.875*30**.5)
    def emit(name,s):
        return quantize(writers[name](s))[0].tolist()
    coeff = {name:emit(name,state) for name in writers}
    coeff.update(withheld=emit('live',torch.zeros_like(state)),aggregate=emit('live',summary),
                 ridge=scaled(beta,80),expansion=scaled(mean,320),
                 linear=scaled(mean[:13],320)+[0]*66)
    # Match the learned coefficient histogram within degree, including zeros.
    rng = np.random.default_rng(3133387)
    w = coeff['live']
    coeff['randomized'] = [w[0]]+rng.permutation(w[1:13]).tolist()+rng.permutation(w[13:]).tolist()
    raw = {a:encode(k,b) for a,b in coeff.items()}
    for a,edit in CUTS.items():
        raw[a] = encode(k,w,edit)
    require(raw['live']==raw['restore'],'reinsertion')
    return dict(prefix=digest(canonical([x,y])),mode=pooled.MODES[k],sign=sign,signs=signs,
                masses=post.ordermass,values=values,state=state[0].tolist(),mean=mean.tolist(),
                coeff=coeff,raw=raw,programs={a:digest(v.encode()) for a,v in raw.items()},
                rules=2*pooled.N*len(x),writer_calls=len(writers)+2)
