"""Evaluator-only ceilings on the two named restricted classes of readouts."""
from bisect import bisect_right
from fractions import Fraction as F
import json
import numpy as np
if __package__:
    from .limits import motion,spectrum
else:
    from limits import motion,spectrum


def max_mass(x,width):
    idx=np.array(sorted(range(len(x)),key=x.__getitem__))
    y=[x[i] for i in idx]
    high=np.array([bisect_right(y,r+width) for r in y])
    def interval(hist):
        c=np.r_[0,hist.ravel()[idx].cumsum()]
        return int((c[high]-c[:-1]).max())
    return interval


def current(h,d,e,gains,persist,length=16):
    """Compute the conditional tolerance maximum using exact integer weights."""
    p,q=np.nonzero(h.sum(1))[0],np.nonzero(h.sum(0))[0]
    mat=h[np.ix_(p,q)]
    count=int(mat.sum())
    base=mat.sum(1)
    late=mat.sum(0)
    gain,other=map(lambda r:F(float(r)),gains)
    scale=gain.denominator*other.denominator
    j=int(gain*scale)
    k=int(other*scale)
    near=max_mass([j*int(v)**2 for v in p],320*scale)
    joint=max_mass([j*int(v)**2+k*int(w)**2 for v in p for w in q],320*scale)
    short=both=0
    c,r=(7**d,10**d) if persist else (0,1)
    b,s=(7**(e-d),10**(e-d)) if persist else (0,1)
    fixed=(r-c)*(s-b)*base[:,None]*late+(r-c)*b*count*mat
    for i,j in zip(*np.nonzero(mat)):
        weight=int(mat[i,j])
        a=(r-c)*base
        a[i]+=c*count
        short+=weight*near(a)
        z=fixed.copy()
        z[i]+=c*(s-b)*count*late
        z[i,j]+=c*b*count**2
        assert z.sum()==r*s*count**2
        both+=weight*joint(z)
    return (d+(e-d)*F(short,r*count**2)+(length-e)*F(both,r*s*count**3))/length


def ceilings(group):
    rng=np.random.default_rng(group)
    u,v=rng.integers(-8,9,size=(2,12))
    d,e=map(int,rng.choice(4,size=2,replace=False)+1)
    gains=rng.uniform(.65,1.35,size=2)
    if d>e:
        u,v,d,e,gains=v,u,e,d,gains[::-1]
    h=spectrum(u,v)
    return dict(motion=[motion(h,d,e,p,gains=gains) for p in (False,True)],
                window=[current(h,d,e,gains,p) for p in (False,True)])


def report():
    data=[ceilings(g) for g in range(611300,611308)]
    out={}
    for k in ('motion','window'):
        rows=[a[k] for a in data]
        per=[sum(v)/2 for v in rows]
        mean=sum(per)/len(per)
        out[k]=dict(mixed=[float(v) for v in per],iid=[float(v[0]) for v in rows],
                    persistent=[float(v[1]) for v in rows],mean=float(mean),exact_mean=str(mean))
    return out


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
