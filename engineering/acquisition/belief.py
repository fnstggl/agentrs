"""Learn a reusable prior from interventions. No imported task generator or identities.

A hypothesis has two latent Boolean programs, composed through one of the
three invertible binary decodings of a four-state observation (modulo bit
swaps and complements). Marginalize instead of picking the first winner.
"""
from functools import lru_cache
from itertools import combinations, permutations, product
import numpy as np

SPLIT = np.array([[0,0,1,1],[0,1,0,1],[0,1,1,0]])
PAIRS = np.array([[0,1],[0,2],[1,2]])
def norm(x):
    return x / x.sum(axis=-1,keepdims=True)

def index(x):
    return (x > 0).astype(int) @ (1 << np.arange(8))

@lru_cache(None)
def catalogue():
    """Unique functions on <=3 switches, grouped by role and polarity symmetries.
    No use of outcomes. Include constant functions for imbalanced machines.
    """
    bits = (np.arange(256)[:,None] >> np.arange(8)) & 1
    mats, families, support, arity, keys = [], [], [], [], []
    for k in range(4):
        # enumerate tables whose every argument matters
        n = 2**k
        values = np.arange(n)
        tt = (np.arange(2**n)[:,None] >> values) & 1
        for j in range(k):
            tt = tt[(tt != tt[:,values ^ (1<<j)]).any(1)]
        images = []
        for p in permutations(range(k)):
            perm = ((values[:,None] >> np.array(p,dtype=int)) & 1) @ (1<<np.arange(k))
            for flip in range(n):
                code = tt[:,perm ^ flip] @ (1<<values)
                images.append(np.minimum(code,(1<<n)-1-code))
        canonical = np.min(images,axis=0)
        start=len(keys)
        key,ids = np.unique(canonical,return_inverse=True)
        keys.extend([(k,int(t)) for t in key])
        for cols in combinations(range(8),k):
            code = bits[:,cols] @ (1<<np.arange(k))
            mats.append(tt[:,code].T.astype('f'))
            families.extend(start+ids)
            support.extend([sum(1<<j for j in cols)]*len(tt))
            arity.extend([k]*len(tt))
    return (np.ascontiguousarray(np.concatenate(mats,1)),np.array(families),
            np.array(support),np.array(arity),keys)

def prior():
    _,f,_,a,keys=catalogue()
    # Give each program size equal weight, except constants.
    return np.array([.04,.32,.32,.32])[a]/np.bincount(a)[a]

def mix(post, index, anchor, pseudo):
    """Dirichlet predictive estimator over groups. Keep within-group proportions."""
    size=index.max()+1
    p=np.bincount(index,post,minlength=size)
    b=np.bincount(index,anchor,minlength=size)
    return norm(anchor * (pseudo + p[index]/b[index]))

class Memory:
    """Learning over tasks from bought replies. Action scores never see evaluation data."""
    def __init__(self, level='type', pseudo=4.):
        _,f,m,a,keys=catalogue()
        self.groups={'type':f,'inputs':m,'size':a,'both':m*len(keys)+f,
                     'exact':np.arange(len(f))}[level]
        self.mass=np.zeros(len(f))
        self.pseudo=pseudo
        self.base=prior()

    def weights(self):
        return mix(self.mass,self.groups,self.base,self.pseudo)

    def commit(self,session,decay=1.0):
        # Posterior counts, not a hard decision. Two expected uses per machine.
        self.mass *= decay
        self.mass += session.counts()

class Session:
    def __init__(self, x, weights, noise=.035):
        self.bits=catalogue()[0][index(x)]
        self.positive=self.bits*(1-2*noise)+noise
        self.weights=weights
        self.like=np.ones((3,len(weights)),dtype='d')
        self.used=set()

    def see(self,i,y):
        if i in self.used or y not in range(4): raise ValueError('invalid feedback')
        self.used.add(i)
        p=self.positive[i]
        self.like *= np.where(SPLIT[:,y,None],p,1-p)
        self.like /= self.like.max()

    def state(self):
        w=self.like*self.weights
        z=w.sum(1)
        return w/z[:,None],norm(z[PAIRS].prod(1))

    def counts(self):
        w,r=self.state()
        return (r @ np.eye(3)[PAIRS].sum(1)) @ w

    def forecast(self):
        w,r=self.state()
        b=self.positive @ w.astype('f').T
        p=np.where(SPLIT,b[...,None],1-b[...,None])
        return np.einsum('ijk,j->ik',p[:,PAIRS[:,0]]*p[:,PAIRS[:,1]],r)

    def joint(self,actions,targets):
        """Exact one-probe expected reduction in held-out log loss under our model.
        Joint responses integrate over BOTH latent programs. Only distinct rows.
        """
        a,t=np.asarray(actions),np.asarray(targets)
        if np.intersect1d(a,t).size: raise ValueError('probe cannot be a fixed target')
        w,r=self.state()
        A,B=self.positive[a],self.positive[t]
        pairs=[]
        for j in range(3):
            v=w[j].astype('f')
            aa,bb=(A@v)[:,None],(B@v)[None,:]
            ab=(A*v) @ B.T
            pairs.append(np.stack([1-aa-bb+ab,bb-ab,aa-ab,ab],-1)[...,2*SPLIT[j,:,None]+SPLIT[j,None,:]])
        joint=sum(u*pairs[l]*pairs[h] for (l,h),u in zip(PAIRS,r))
        joint=joint.clip(1e-12)
        joint /= joint.sum((2,3),keepdims=True)
        return joint

    def utility(self,actions,targets):
        joint=self.joint(actions,targets)
        indep=joint.sum(2,keepdims=True)*joint.sum(3,keepdims=True)
        return (joint*np.log(joint/indep)).sum((2,3)).mean(1)

def identify(x,y,prefix,base):
    s=Session(x,base)
    for i in prefix: s.see(i,int(y[i]))
    return s

def fit(x,y,n=16,level='type',passes=1,pseudo=4.):
    """Offline EM with an exact E-step on the revealed prefix. No task metadata."""
    mat,f,*_=catalogue()
    ids=index(x[:,:n])
    m=Memory(level,pseudo)
    for _ in range(passes):
        p=m.weights()
        m.mass *= 0
        for row,obs in zip(ids,y):
            errors=SPLIT[:,obs[:n]].astype('f')
            b=mat[row]
            d=errors.sum(1)[:,None]+b.sum(0)-2*errors@b
            lik=(.035/.965)**d.astype('d')
            z=lik@p
            r=norm(z[PAIRS].prod(1))
            m.mass += ((r @ np.eye(3)[PAIRS].sum(1)/z) @ lik)*p
    return m
