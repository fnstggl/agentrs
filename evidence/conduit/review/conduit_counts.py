"""Exact contact-count marginal from reachability histograms."""
from functools import lru_cache
from fractions import Fraction
from math import comb
import numpy as np
if __package__:
    from . import conduit_math as c
else:
    import conduit_math as c


@lru_cache(None)
def law():
    a,b=c.histogram_by_size()
    meet=np.array([[int(bool(s&t)) for t in range(8)] for s in range(8)])
    successes=a@meet@b.T
    denominator=a.sum(1)[:,None]*b.sum(1)[None,:]
    prob={}
    conditioned=[]
    for k in range(31):
        num=den=0
        for i in range(13):
            j=k-i
            if not 0<=j<=18:
                continue
            u,v=int(successes[i,j]),int(denominator[i,j])
            c.check(v==comb(12,i)*comb(18,j),'counts')
            prob[i,j]=Fraction(u,v)
            num+=u
            den+=v
        c.check(den==comb(30,k),'total')
        conditioned.append(Fraction(num,den))
    c.check([i for i,p in enumerate(conditioned) if 2*p>=1]==list(range(14,31)),
            'threshold')
    return prob,conditioned


@lru_cache(None)
def contour(scale):
    prob,_=law()
    limits=[]
    for left in range(12*scale+1):
        i,fx=divmod(left,scale)
        for right in range(18*scale+1):
            j,fy=divmod(right,scale)
            mass=sum(x*y*prob[i+dx,j+dy]
                     for dx,x in enumerate((scale-fx,fx)) if x
                     for dy,y in enumerate((scale-fy,fy)) if y)
            if 2*mass>=scale*scale:
                limits.append(right)
                break
        else:
            limits.append(18*scale+1)
    return tuple(limits)


def report():
    prob,counts=law()
    return dict(marginal=c.sha([[p.numerator,p.denominator] for _,p in sorted(prob.items())]),
                boundary=[[p.numerator,p.denominator] for p in counts[13:15]],
                contours={str(k):c.sha(contour(k)) for k in (5,6)})


def role(cols,y):
    # Recompute the complete membership products of every proposed state.
    # No carried counts or sums from the prior proposal.
    rng=np.random.Generator(np.random.PCG64(252290))
    perm=np.array([rng.permutation(30) for _ in range(16)])
    left=rng.integers(12,size=(2048,16))
    right=rng.integers(12,30,size=(2048,16))
    cutoff=np.log(rng.random((2048,16)))
    ix=np.arange(16)
    q=law()[0]
    prob=np.array([[float(q[i,j]) for j in range(19)] for i in range(13)])
    ll=np.log(np.maximum(np.stack((1-prob,prob)),.0001))
    words=np.ascontiguousarray(cols.T,dtype=float)
    total=words[:30].sum(0)
    def rate(p):
        assigned=np.zeros((16,30))
        assigned[ix[:,None],p[:,:12]]=1
        begin=(assigned@words[30:]).astype(int)
        end=(total-assigned@words[:30]).astype(int)
        return ll[y,begin,end].sum(1)
    now=rate(perm)
    histogram=np.zeros((16,30),dtype=int)
    accepts=0
    for step in range(len(left)):
        trial=perm.copy()
        u,v=left[step],right[step]
        trial[ix,u]=perm[ix,v]
        trial[ix,v]=perm[ix,u]
        score=rate(trial)
        take=score-now>cutoff[step]
        perm[take]=trial[take]
        now[take]=score[take]
        accepts+=int(take.sum())
        if step>=1024:
            histogram[ix[:,None],perm[:,:12]]+=1
    return accepts,histogram.sum(0).tolist()


def check_weighted(spec,work,name,cols,y,stats):
    instant=bool(np.any(y.reshape(-1,8)[:,0]))
    c.check(spec[0]==4 and work['instant']==instant and work['singles']==30,'weighted timing')
    if instant:
        expected=[[0]*30,[1]*30,[14]]
        stats['current_count']+=1
    else:
        if name=='mass':
            scale=5
            a=[2]*30
        else:
            scale=6
            count,total=role(cols,y)
            c.check(work['votes']==total and work['accept']==count and
                    work['attempts']==32768 and work['draws']==16384,'posterior draws')
            stats['chains']+=16
            stats['accepts']+=count
            a=[x*6//16384 for x in total]
            order=sorted(range(30),key=lambda j:-(6*total[j]%16384))
            for j in order[:72-sum(a)]:
                a[j]+=1
        expected=[a,[scale-v for v in a],list(contour(scale))]
    c.check(spec[1]==expected,'weighted cuts')
    stats['weighted_checks']+=1
