"""Paired order selection. Only complete paid prefixes and frozen numeric weights."""
from random import Random
import numpy as np
from .features import counts
from .propose import predict,recover
from .records import require,canonical,digest

INITIAL = [1,1,2,2,3,3,4,4,5,6,7,8,9,10]
POLICIES = ('two','one','blind','shuffle')
EARLY = np.arange(14,0,-1,dtype=np.float64)/14
L,R = np.triu_indices(14,1)


def candidates(n,size):
    r = Random(9613320+n)
    active = range(1,size+1)
    for _ in range(33):
        yield [r.choice(active) for _ in range(14)]
        yield r.sample(active,14)
        yield [q for q in r.sample(active,7) for _ in (0,1)]
        roles = r.sample(active,10)
        yield [q for q in roles[:4] for _ in (0,1)]+roles[4:]


def probabilities(x,y,size,weights):
    v = counts([x],[y],size)[0]
    z = predict(v,weights,2).astype(np.float64)
    return 1/(1+np.exp(-.5*(z+z.T)))


def menu(x,y,size,weights):
    n = len(x)
    require(3<=n<=31 and len(y)==n,'history')
    p = probabilities(x,y,size,weights)
    certain = p*(1-p)*4
    w = np.array(list(candidates(n,size)),np.int32)-1
    ids = np.array(x[2:],np.int32)-1
    require(ids.min()>=0 and ids.max()<size,'active')
    present = np.eye(size)[ids]
    count = present.sum((0,1))
    used = present.max(1)
    early = (present*EARLY[None,:,None]).sum((0,1))
    pair = used.T@used
    u,v = w[:,L],w[:,R]
    different = (u!=v)
    width = different.sum(1)
    def average(values):
        return (values*different).sum(1)/np.maximum(width,1)
    def leading(values):
        return (values*EARLY).sum(1)/EARLY.sum()
    first = leading(1/(1+early[w]))
    rarity = average(1/(1+pair[u,v]))
    uncertain = average(certain[u,v])
    score = first+rarity+uncertain
    picks = np.r_[np.arange(4),4+4*score[4:].reshape(-1,4).argmax(0)+np.arange(4)]
    options = w[picks]
    stats = np.stack([first,rarity,uncertain,average(p[u,v]),
                      leading(1/(1+count[w])),leading(certain.mean(1)[w]),
                      leading(p.mean(1)[w]),leading((count==0)[w]),
                      average(certain[u,v]/(1+pair[u,v])),score],1)[picks]
    # These expose session contents, never an installation or policy tag.
    z = np.asarray(y[2:])^y[0][0]
    signal = np.array([1.,min(n/16,1.),z[0,1],z.mean(),z[:,:7].mean(),
                       z[:,7:].mean(),z.sum(1).std()/10,certain.mean(),
                       p.mean(),p.std(),np.std(early)/(n-2)])
    group = np.eye(8)
    raw = np.concatenate([group,stats],1)
    design = (raw[:,:,None]*signal).reshape(8,-1)
    return (options+1).tolist(),design,p


def fit(features,returns):
    n = len(features)
    x = (features-features.mean(1,keepdims=True)).reshape(8*n,-1)
    scale = x.std(0)
    scale[scale<1.e-8] = 1.
    x /= scale
    y = (returns-returns.mean(1,keepdims=True)).reshape(8*n,-1)
    coefficients = np.linalg.solve(x.T@x+100*np.eye(x.shape[1]),x.T@y)/scale[:,None]
    return coefficients


def values(features,n,theta):
    results = (features-features.mean(0))@theta['beta']
    table = {k:v.tolist() for k,v in zip(('one','two','shuffle'),results.T)}
    table['blind'] = theta['blind'][int(n>=10)].tolist()
    return table


def choose(x,y,size,weights,theta,name):
    candidates_,design,p = menu(x,y,size,weights)
    scores = values(design,len(x),theta)
    selected = {k:int(np.argmax(v)) for k,v in scores.items()}
    a = selected[name]
    return candidates_[a],dict(prior=theta['sha'],menu=digest(canonical(candidates_)),
        forecast=digest(p.tobytes()),features=digest(design.tobytes()),
        scores=scores,actions=selected,index=a,offered=132)
