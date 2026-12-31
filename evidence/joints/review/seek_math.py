"""Independent probe menu and conditional-posterior variance calculation."""
from functools import lru_cache
from itertools import combinations, product
import numpy as np
from joints.review import joint_lineage as line, joint_policy as pol
s,h,require=pol.s,pol.h,pol.require
ARMS=('seeker','flat','scramble','known')
NAMES=('late','uniform','late_shuffled')
M=len(line.WORLD)
CUTS=np.asarray(line.ENDS+[M])
SIZE=np.diff(CUTS)
INDEX=np.repeat(np.arange(len(SIZE)),SIZE)


def priors(trained):
    columns=[]
    for name in NAMES:
        p=np.asarray(trained[name],float)
        require(p.shape==(7,) and np.min(p)>0 and abs(p.sum()-1)<1e-12,'prior')
        columns.append([*(.4*p[:6]),.4+.4*p[6],.2])
    columns.append([0.,0.,0.,0.,.2,.2,.4,.2])
    return np.asarray(columns)/SIZE


def designed():
    original=pol.menu()
    require(len(original)==432,'Info rows')
    yield from original
    for a,b in product(range(2),repeat=2):
        for size in (2,3):
            for parts in combinations(range(5),size):
                for flags in product((0,1),repeat=size):
                    yield [a,b+2]+[16*k+9+3*f for k,f in zip(parts,flags)]


def signature():
    # The first coordinate is one exactly when position-one clamps
    # have not moved. The remaining twenty read the local relation.
    tests=[[3,4]]+[[a,b+2,16*k+9] for k,a,b in product(range(5),range(2),range(2))]
    return tests


@lru_cache(1)
def allowed():
    return np.asarray([s.table(shift,v)+[s.UNIVERSE] for shift,v in line.WORLD],np.uint16).T.copy()


def choices(words):
    token=allowed()
    return np.asarray([np.bitwise_and.reduce(token[w+[88]],axis=0)!=0 for w in words],dtype=bool)


class Menu:
    def __init__(self):
        self.basis=signature()
        raw=choices(self.basis).T
        expected=np.array([[not shift]+[(p>>i)&1 for p in masks for i in range(4)]
                           for shift,masks in line.WORLD])
        require(np.array_equal(raw,expected) and len(set(map(bytes,np.packbits(raw,axis=1))))==M,
                'separating basis')
        tests=list(designed())
        keep={}
        for w,c in zip(tests,np.packbits(choices(tests),axis=1),strict=True):
            s.validate(w)
            keep.setdefault(bytes(c),w)
        self.words=list(keep.values())
        self.size=len(self.words)
        self.by_word={tuple(w):i for i,w in enumerate(self.words)}
        self.bits=choices(self.words).astype(float)
        self.ids=raw.astype(float)
        self.moment=np.column_stack((np.ones(len(raw)),self.ids))
        self.part=[self.bits[:,a:b].copy() for a,b in zip(CUTS,CUTS[1:])]
        require(self.words[:2]==s.START,'openers')
        self.info=dict(queries=self.size,initial=len(tests),basis=len(self.basis),models=M,
                  menu=s.sha(self.words),identity=s.sha(self.basis),catalog=s.sha(line.WORLD))

    def encode(self,x):
        return [self.by_word[tuple(w)] for w in x]


@lru_cache(None)
def cell(n,paid_ones,code):
    # For one truth vector, joint integer masses of a history and the
    # history plus a one on either possible next clean bit. Common scale
    # is 20**(n+1) times the display-prior denominator.
    true,both=divmod(code,33)
    powers=(n-paid_ones-true+both,paid_ones-both,true-both,both)
    require(min(powers)>=0,'count')
    total=low=high=0
    for a,b in s.HEADS:
        r=(20-a)**powers[0]*a**powers[1]*(20-b)**powers[2]*b**powers[3]
        total+=r
        low+=r*a
        high+=r*b
    return 20*total,low,high-low


def sufficient(z,y):
    codes=np.asarray(33*z.sum(axis=0)+np.asarray(y,dtype=int)@z,dtype=int)
    return len(y),sum(y),codes


def weights(n,t,codes):
    possible,inv=np.unique(codes,return_inverse=True)
    return np.asarray([cell(n,t,int(v)) for v in possible],float)[inv]


def terminal(menu,priors,counts):
    a=weights(*counts)
    w=priors[:,INDEX]*a[:,0]
    w/=w.sum(1,keepdims=True)
    marginal=w@menu.ids
    return w,np.mean(marginal*(1-marginal),axis=1)


def forecast(menu,priors,counts):
    # Factor by shape. Each query answer has a single bit, so only
    # the unconditioned and positive-reply joint measures are needed.
    a=weights(*counts)
    current=np.add.reduceat(a[:,0,None]*menu.moment,CUTS[:-1],axis=0)
    blocks=[]
    for i,(j,k) in enumerate(zip(CUTS,CUTS[1:])):
        baseline=a[j:k,1]@menu.moment[j:k]
        slope=menu.moment[j:k]*a[j:k,2,None]
        bit=menu.part[i]@slope
        bit+=baseline
        blocks.append(bit.ravel())
    joint=(priors@np.vstack(blocks)).reshape(len(priors),menu.size,-1)
    before=priors@current
    joint/=before[:,None,:1]
    before/=before[:,:1]
    p=joint[:,:,0]
    plus=joint[:,:,1:]
    yes=plus/p[:,:,None]
    no=(before[:,None,1:]-plus)/(1-p[:,:,None])
    gain=np.mean((yes-no)**2,axis=2)*p*(1-p)
    require(np.isfinite(gain).all() and p.min()>0 and p.max()<1,'conditional gain')
    return p,gain,np.mean(before[:,1:]*(1-before[:,1:]),axis=1)
