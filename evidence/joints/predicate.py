"""Synthesize allowed conjunctions and share prevalence under coordinate changes."""
import itertools
from random import Random
import numpy as np
from lab.joints import LEVELS
from work.route import digest,require


def predicates():
    specs = [0]
    for a,b in itertools.product((0,1),repeat=2):
        specs += [p | (1<<(2*a+b)) for p in specs]
    return sorted(specs)


def orbit(s):
    # Independent flips on the two arguments. No exchange of argument role.
    return sorted({sum(((s>>(j^flip))&1)<<j for j in range(4)) for flip in range(4)})


GROUPS = [orbit(s) for s in predicates() if s==min(orbit(s))]


def likelihood(x,y):
    require(x==[[],[0,1]]+[[i,2+j,9] for i in (0,1) for j in (0,1)]*2,'practice format')
    # Marginalize both display and orientation, retaining a local shape posterior.
    all_bits = np.array([[1,0]+[(s>>i)&1 for i in range(4)]*2 for s in predicates()])
    p = LEVELS[:,all_bits].reshape(-1,len(x))
    paid = np.asarray(y,dtype=np.int8)
    require(paid.shape==(1000,10) and np.all((paid==0)|(paid==1)),'responses')
    index = paid@(1<<np.arange(10))
    patterns = (np.arange(1024)[:,None]>>np.arange(10))&1
    scores = np.ones((1024,len(p)))
    for t in range(10):
        scores *= np.where(patterns[:,t,None],p[:,t],1-p[:,t])
    means = scores.reshape(1024,len(LEVELS),16).mean(axis=1)
    result = np.array([means[:,g].mean(axis=1) for g in GROUPS]).T
    require(np.max(np.abs(result.sum(axis=0)-1))<1.e-12,'normalization')
    return result[index]


def fit(scores):
    w = np.full(len(GROUPS),1./len(GROUPS))
    steps = []
    count = len(scores)
    for _ in range(40):
        total = scores@w
        counts = np.sum(scores*w/total[:,None],axis=0)
        steps.append(dict(w=w.tolist(),logp=float(np.log(total).sum()),
                          objective=float(np.log(total).sum()+np.log(w).sum())))
        w = (1+counts)/(count+len(w))
    require(min(np.diff([a['objective'] for a in steps]))>-1e-9,'objective')
    return w.tolist(),dict(n=count,commit=digest(scores.tobytes()),steps=steps)


def practice(h,x,y):
    scramble = Random(952000+h)
    corrupted = []
    for row in y:
        tail = row[2:]
        scramble.shuffle(tail)
        corrupted.append(row[:2]+tail)
    priors = dict(uniform=[1./len(GROUPS)]*len(GROUPS))
    details = {}
    for tag,rows in [('',y),('_shuffled',corrupted)]:
        scores = likelihood(x,rows)
        for stage,n in [('early',100),('late',1000)]:
            w,d = fit(scores[:n])
            priors[stage+tag] = w
            details[stage+tag] = d
    return dict(h=h,priors=priors,groups=GROUPS,details=details)
