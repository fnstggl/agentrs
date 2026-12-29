"""Joint discovery of reusable response maps and the inputs that call them.

Only X and purchased replies enter the agent. The supplied language is a function
of two distinct ordered inputs with shared input alphabets and four arbitrary class
names. There is no library of functions. The replay-free test never updates the
table from a scoring set. All interventions are charged equally.
"""
from itertools import permutations
import numpy as np

SYMBOLS=5
CLASSES=4
INPUTS=8
CELLS=SYMBOLS**2
NOISE=.02
MAP=np.array(list(permutations(range(CLASSES))))
PAIR=np.array(list(permutations(range(INPUTS),2)))
N,K=len(PAIR),len(MAP)
def address(x):
    return x[...,PAIR[:,0]]*SYMBOLS+x[...,PAIR[:,1]]

def normalize(x):
    return x/x.sum(-1,keepdims=True)

def softmax(z):
    return normalize(np.exp(z-z.max(-1,keepdims=True)))

def fit(x,y,seed,restarts=4,steps=18):
    """Approximate EM. Hidden assignment = ordered columns x output permutation.
    A different assignment per source episode. All share the unknown table.
    Counters use only observed inputs and labels. No task identity or known operation.
    Class permutation and transposition are unidentifiable and unimportant.
    """
    if x.shape[:2]!=y.shape: raise ValueError('one response per observed row')
    b,n=y.shape
    idx=address(x).transpose(0,2,1)
    # Map observed class to latent class. Flatten assignment-specific cell counts.
    observed=idx*CLASSES+y[:,None,:]
    offset=np.arange(b*N).reshape(b,N,1)*(CELLS*CLASSES)
    c=np.bincount((observed+offset).ravel(),minlength=b*N*CELLS*CLASSES).reshape(b*N,-1).astype(float)
    rng=np.random.default_rng(seed)
    best=-np.inf
    for _ in range(restarts):
        q=softmax(1.4*rng.normal(size=(CELLS,CLASSES)))
        for j in range(steps+1):
            # [b*N, K] log P(replies | inputs, assignment)
            log=np.log((1-NOISE)*q+NOISE/CLASSES)
            evidence=(c@log[:,MAP].reshape(CELLS,K,CLASSES).transpose(0,2,1).reshape(-1,K)).reshape(b,N*K)
            if j==steps: break
            resp=softmax(evidence).reshape(b*N,K)
            # Invert each permutation to accumulate expected latent counts.
            v=(resp.T@c).reshape(K,CELLS,CLASSES)
            counts=np.take_along_axis(v,np.argsort(MAP,axis=1)[:,None,:],axis=2).sum(0)
            q=normalize(counts+.08)
        top=evidence.max(1)
        ll=(top+np.log(np.exp(evidence-top[:,None]).mean(1))).sum()
        if ll>best: best,model=float(ll),q.copy()
    return model,best

class Agent:
    """Infer both routes and usefulness of memory. A fresh map also competes.
    For fresh maps each cell has a latent class with uniform prior. The same
    unknown class must explain every visit to this cell, including sensor noise.
    """
    def __init__(self,x,table=None,old=.65):
        self.cells=address(x)
        self.post=np.full((N,CELLS,CLASSES),1./CLASSES)
        self.id=np.arange(N)
        self.old=0. if table is None else old
        if table is not None:
            self.lookup=((1-NOISE)*table[:,MAP]+NOISE/CLASSES)
            self.pr=np.full((N,K),self.old/(N*K))
        self.base=np.full(N,(1.-self.old)/N)
        self.has=table is not None
        self.used=set()

    def forecast(self,ids):
        # Mix predictions of every surviving input binding and class alignment.
        p=self.post[self.id,self.cells[ids]]
        p=np.einsum('anc,n->ac',p,self.base)*(1-NOISE)+self.base.sum()*NOISE/CLASSES
        if self.has: p+=np.einsum('ankc,nk->ac',self.lookup[self.cells[ids]],self.pr)
        return normalize(p)

    def see(self,i,y):
        if i in self.used: raise ValueError('duplicate observation')
        self.used.add(i)
        at=self.cells[i]
        e=np.full(CLASSES,NOISE/CLASSES); e[y]+=1.-NOISE
        b=self.post[self.id,at]*e
        self.base*=b.sum(1)
        self.post[self.id,at]=normalize(b)
        if self.has:
            self.pr*=self.lookup[at,:,y]
            total=self.base.sum()+self.pr.sum()
            self.pr/=total
        else: total=self.base.sum()
        self.base/=total
        self.old=1.-self.base.sum()

    def direction(self):
        return self.base+self.pr.sum(1) if self.has else self.base.copy()

    def ask(self,legal):
        # Exact MI between a potential reply and the unordered pair of inputs.
        # Entropy about output names alone should not buy an intervention.
        at=self.cells[legal]
        joint=(self.post[self.id,at]*(1-NOISE)+NOISE/CLASSES)*self.base[:,None]
        if self.has: joint+=np.einsum('ankc,nk->anc',self.lookup[at],self.pr)
        joint=joint[:,FORWARD]+joint[:,REVERSE]
        marg=joint.sum(1,keepdims=True)*joint.sum(2,keepdims=True)
        gain=(joint*(np.log(joint.clip(1e-100))-np.log(marg.clip(1e-100)))).sum((1,2))
        return legal[gain.argmax()]

FORWARD=np.where(PAIR[:,0]<PAIR[:,1])[0]
REVERSE=np.array([np.where((PAIR==p[::-1]).all(1))[0][0] for p in PAIR[FORWARD]])
