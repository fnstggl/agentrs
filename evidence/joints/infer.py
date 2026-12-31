"""Finite structural prior, full likelihood and projected posterior decisions."""
import itertools
import numpy as np
from lab.joints import LEVELS
from work.route import digest, canonical
from .design import proposals, random_words, fixed

PLAIN = (15,)*5
CATALOG = [(False,PLAIN),(True,PLAIN)]
CATALOG.extend((False,m) for m in itertools.product((6,9),repeat=5))
CATALOG.extend((False,m) for m in itertools.product((14,13,11,7),repeat=5))
PRIOR = np.array([.4,.2]+[.2/32]*32+[.2/1024]*1024)
RISK = 2048


def compile_bits(catalog):
    """Per token, intersect the set of still possible mount configurations."""
    a = np.zeros((89,len(catalog)),np.uint16)
    s = np.arange(16)
    for t in range(8):
        i,b = divmod(t,2)
        alt = i%3+1 if i and b else i
        slots = np.array([alt if r else i for r,_ in catalog])
        a[t] = ((((s[:,None]>>slots)&1)==b).T@(1<<s)).astype(np.uint16)
    local = np.array([m for _,m in catalog], np.int32)
    for i,j in itertools.permutations(range(4),2):
        offset = 2*((s>>i)&1)+((s>>j)&1)
        for k in range(5):
            a[8+16*k+4*i+j] = (((local[:,k,None]>>offset)&1)@(1<<s)).astype(np.uint16)
    a[88] = 65535
    return a


def design(tokens,x):
    out = np.empty((len(x),tokens.shape[1]),bool)
    for i,w in enumerate(x):
        v = tokens[88].copy()
        for t in w:
            v &= tokens[t]
        out[i] = v != 0
    return out


def update(w,z,y):
    p = LEVELS.T[z.astype(np.intp)]
    v = w*(p if y else 1-p)
    return v/v.sum()


def posterior(z,y,prior=PRIOR):
    w = np.repeat(prior[:,None]/len(LEVELS),len(LEVELS),axis=1)
    for r,b in zip(z,y,strict=True):
        w = update(w,r,b)
    return w


def forecast(z,w):
    mass = w@LEVELS
    return mass[:,0].sum()+z@(mass[:,1]-mass[:,0])


def head_grid(z,y):
    """Fit every candidate head from its own fresh counts."""
    s = np.array(y,dtype=float)
    n = z.sum(axis=0)
    h = s@z
    count = np.stack([len(y)-n-s.sum()+h,s.sum()-h,n-h,h],axis=1)
    factors = np.array([1-LEVELS[:,0],LEVELS[:,0],1-LEVELS[:,1],LEVELS[:,1]])
    odds = np.exp(count@np.log(factors))
    return (odds@LEVELS)/odds.sum(axis=1,keepdims=True)


def project(z,y,goals,w):
    """Risk under the posterior, including calibration induced by each program."""
    mean = forecast(goals,w)
    b = head_grid(z,y)
    p = b[:,0]+goals*(b[:,1]-b[:,0])
    return np.square(p-mean[:,None]).mean(axis=0)


def entropy(x):
    return -x*np.log(x)-(1-x)*np.log1p(-x)


class Grid:
    def __init__(self):
        self.words = proposals()
        self.integration = random_words(418866,RISK,True)
        self.tokens = compile_bits(CATALOG)
        self.options = design(self.tokens,self.words).astype(float)
        self.goals = design(self.tokens,self.integration).astype(float)

    def stats(self):
        return dict(queries=len(self.words),goals=len(self.integration),models=len(CATALOG),
                    bytes=sum(t.nbytes for t in (self.tokens,self.options,self.goals)),
                    pool=digest(canonical(self.words)),integration=digest(canonical(self.integration)))

    def choose(self,x,y,buyer):
        current = design(self.tokens,x)
        w = posterior(current,y)
        if buyer=='info':
            p = forecast(self.options,w)
            e = w@entropy(LEVELS)
            gain = entropy(p)-(e[:,0].sum()+self.options@(e[:,1]-e[:,0]))
            index = len(x) if len(x)<2 else int(np.argmax(np.round(gain,13)))
            return self.words[index],dict(index=index,p=float(p[index]),gain=float(gain[index]),
                options=len(p),proposals=digest(p.tobytes()+gain.tobytes()),
                mode=[float(m.sum()) for m in (w[:1],w[1:2],w[2:34],w[34:])])
        word = fixed(buyer)[len(x)]
        p = forecast(design(self.tokens,[word]),w)
        return word,dict(p=float(p[0]))

    def fit(self,x,y,method):
        z = design(self.tokens,x)
        w = posterior(z,y)
        if method == 'map':
            value = -w.sum(axis=1)
        elif method == 'project':
            value = project(z,y,self.goals,w)
        else:
            raise ValueError(method)
        j = int(np.argmin(np.round(value,13)))
        shift, masks = CATALOG[j]
        return shift, list(masks), dict(models=len(CATALOG),chosen=j,objective=float(value[j]),
                    probabilities=digest(w.tobytes()),ranks=digest(value.tobytes()))
