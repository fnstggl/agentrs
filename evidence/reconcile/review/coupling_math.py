"""Independent NumPy likelihood, exchange and reverse-mode calculations."""
from itertools import combinations
import numpy as np

COUNTS = {'direct': [4,4,4,4], 'range':[4,6,4,2], 'peak':[1,3,5,7]}
MOVES = [(i,j,t) for t in (1,2,3) for i,j in combinations(range(9),2)]


def require(value, context):
    if not value:
        raise ValueError(context)


def columns(spec, reports):
    law,p,q = spec
    h,x,y,b = np.asarray(reports,dtype=np.int64).transpose(1,0,2)
    z = x[:,p]
    if law == 'range':
        z = np.abs(z-y[:,q])
    if law == 'peak':
        z = np.maximum(z,h[:,q])
    freq = np.asarray(COUNTS[law])[b]/16.
    return np.log(1+.6/(.4*freq)) * (z == b)


def alternative(spec, k):
    law,p,q = spec
    i,j,bits = MOVES[k]
    p,q = list(p),list(q)
    if bits & 1:
        p[i],p[j] = p[j],p[i]
    if bits & 2:
        q[i],q[j] = q[j],q[i]
    return law,p,q


def contrast(spec, reports):
    baseline = columns(spec,reports)
    n = 36 if spec[0]=='direct' else 108
    diffs = []
    for k,(i,j,_) in enumerate(MOVES[:n]):
        new = columns(alternative(spec,k),reports)
        diffs.append((new-baseline)[:,[i,j]])
    return baseline.sum(1)+9*np.log(.4),np.array(diffs).transpose(2,0,1)


def evidence(spec, reports, paid):
    flip = paid[1][1]
    target = np.full(48,-1)
    for i,v in paid:
        target[i] = int(v!=flip)
    yes = np.flatnonzero(target[2:]==1)+2
    rest = np.flatnonzero(target[2:]==-1)+2
    z,(d,e) = contrast(spec,reports)
    a = d+e
    y = a[:,yes]
    u = np.log((1+np.exp((z+a)[:,rest]))/(1+np.exp(z[rest])))
    def single(v):
        marginal = np.log((1+np.exp((v+z)[:,rest]))/(1+np.exp(z[rest])))
        return (v[:,yes].sum(1)+marginal.sum(1))
    left,right = single(d),single(e)
    odds = y.sum(1)+u.sum(1)
    fi = [y.sum(1)/10,u.sum(1)/10,np.minimum(left,right)/8,np.maximum(left,right)/8,
          (odds-left-right)/4,np.sum(abs(y),1)/16,np.sum(abs(u),1)/16,
          np.maximum(y,0).sum(1)/8,np.sign(d[:,2:]*e[:,2:]).mean(1),np.sum(y*y,1)/64,
          np.sum(u*u,1)/64]
    fi += [np.full_like(odds,v) for v in (len(yes)/16,len(rest)/32,(z[2:]>=0).mean())]
    return np.asarray(fi).T,odds


def sample(batch):
    fields = []
    for row in batch:
        f,r = evidence(row['pivot'],row['x'],row['paid'])
        intercept,change = contrast(row['pivot'],row['future'])
        n = len(r)
        fields.append((np.pad(f,((0,108-n),(0,0))),np.pad(r,(0,108-n)),np.arange(108)<n,
                       intercept,np.pad(change.sum(0),((0,108-n),(0,0))),row['labels']))
    return tuple(np.asarray(field,dtype=float) for field in zip(*fields))


def sigmoid(z):
    return np.exp(-np.logaddexp(0.,-z))


def params(net):
    return {k:t.detach().numpy().astype(float) for k,t in net.named_parameters()}


def forward(weights, x, raw, valid, rounds):
    # Two proposals for the same two endpoints contribute twice to one another.
    n = x.shape[1]
    pair = np.array([m[:2] for m in MOVES[:n]])
    adjacency = (pair[:,None,:,None]==pair[None,:,None,:]).sum((2,3)).astype(float)
    np.fill_diagonal(adjacency,0.)
    def linear(inp, name):
        return inp @ weights[name+'.weight'].T + weights[name+'.bias']
    def score(h):
        return raw+linear(h,'score')[:,:,0]
    encoded = linear(x,'encoder')
    h = np.tanh(encoded)
    saved = []
    for _ in range(rounds-1):
        p = valid*sigmoid(score(h))
        p = p[...,None]
        den = 1+adjacency@p
        message = (adjacency@(h*p))/den
        joined = np.concatenate((h,message),axis=2)
        saved.append((h,p,den,message,joined))
        h = np.tanh(encoded+linear(joined,'step'))
    return score(h),(h,adjacency,saved)


def objective(weights, batch, mode):
    """Differentiate the likelihood in double precision without autograd."""
    x,raw,valid,base,delta,y = batch
    if mode=='shuffled':
        y = np.concatenate((y[:,-1:],y[:,:-1]),axis=1)
    s,(h,adj,saved) = forward(weights,x,raw,valid,1 if mode=='single' else 3)
    s = s[...,None]
    # Posterior odds of a match when the pair switch is integrated out.
    logfactor = np.logaddexp(0,s+delta)-np.logaddexp(0,s)
    total = logfactor+base[:,None,:]
    increment = np.logaddexp(0,total)-np.logaddexp(0,base[:,None,:])-y[:,None,:]*logfactor
    loss = (increment.mean(2)*valid).sum()/len(y)
    dp = ((sigmoid(total)-y[:,None,:])*(sigmoid(s+delta)-sigmoid(s))).mean(2)
    ds = (dp*valid/len(y))[...,None]
    grads = {k:np.zeros_like(v) for k,v in weights.items()}
    def back(name,g,t):
        grads[name+'.bias'] += g.sum((0,1))
        grads[name+'.weight'] += g.reshape(-1,g.shape[-1]).T @ t.reshape(-1,t.shape[-1])
        return g@weights[name+'.weight']
    dh = back('score',ds,h)
    enc = np.zeros_like(h)
    for prev,p,den,message,joined in reversed(saved):
        d = (1-h*h)*dh
        enc += d
        dh,dm = np.split(back('step',d,joined),2,axis=2)
        dc = adj.T@(dm/den)
        da = adj.T@(-(dm*message).sum(2,keepdims=True)/den)
        dp = da + (dc*prev).sum(2,keepdims=True)
        dh = dh+dc*p+back('score',dp*p*(1-p),prev)
        h = prev
    back('encoder',enc+dh*(1-h*h),x)
    return loss,grads


def choose(odds):
    occupied = set()
    selected = []
    for k in sorted(range(len(odds)),key=lambda j:-odds[j]):
        mass = int(.5+32*sigmoid(odds[k]))
        i,j,_ = MOVES[k]
        if mass and i not in occupied and j not in occupied:
            occupied.update((i,j))
            selected.append([k,mass])
    return selected
