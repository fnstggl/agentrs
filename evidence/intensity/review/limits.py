"""Finite-history and sign-reversal checks using disjoint example parameters."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from math import erf,sqrt
import numpy as np

U=[4]*12
V=[4,-4]*6


def features(x,u,v,d,e,motion):
    p,q,out=[],[],[]
    for t,code in enumerate(x):
        if not 0<=code<=4096:
            raise ValueError('frame')
        a=[2*((code-1)>>j&1)-1 if code else 0 for j in range(12)]
        p.append(sum(i*j for i,j in zip(u,a)))
        q.append(sum(i*j for i,j in zip(v,a)))
        r,s=p[t-d] if t>=d else 0,q[t-e] if t>=e else 0
        out.append([(p[t]-r)**2,(q[t]+s)**2] if motion else [p[t]**2+r*r,q[t]**2+s*s])
    return out


def witnesses():
    result=[]
    for restricted,left,right in [('Window',[256,256],[256,3841]),('Motion',[256,64],[256,1024])]:
        def paths(x,m):
            return features(x*4,U,V,1,2,m)
        memory=restricted=='Motion'
        z=paths(left,memory)
        assert paths(right,memory)==z
        a,b=paths(left,not memory),paths(right,not memory)
        assert a[0]==b[0] and all(abs(x[0]-y[0])==1024 and x[1]==y[1] for x,y in zip(a[1:],b[1:]))
        result.append(dict(restricted=restricted,x=[left*4,right*4],locked=z,true_paths=[a,b]))
    return result


def weak_twins():
    pair=[[1,0]+[0]*10,[0,1]+[0]*10]
    w=[4,4,2,2,4,4,2,2]
    for x in [[0]*8,[0]*7+[4096]]:
        assert features(x,*pair,1,2,True)==features(x,*pair,1,2,False)
    delta=[sum(u)-sum(v) for u,v in zip(features(w,*pair,1,2,False),features(w,*pair,1,2,True))]
    assert delta==[0,2]+[4]*6
    norm=sqrt(sum(t*t for t in delta))*1.35
    return dict(order=w,unit_difference=delta,maximum_norm=norm,
                identification={str(n):.5*(1+erf(norm*sqrt(n-2)/(320*sqrt(2)))) for n in (16,32)})


def spectrum(u,v):
    x=np.array(list(product((-1,1),repeat=len(u))),dtype='i8')
    p,q=np.abs(x@np.array([u,v]).T).T
    z=max(p.max(),q.max())+1
    h=np.zeros((z,z),'i8')
    np.add.at(h,(p,q),1)
    return h


def moment(h,fn,scale=1):
    return F(int(np.sum(h*fn)),int(h.sum())*scale)


def motion(h,d,e,persist,length=16,gains=(F(13,20),F(13,20))):
    """Exact lower bound on error for a predictor invariant to each frame sign."""
    L=int(h.sum())
    a=np.arange(len(h),dtype='i8')
    # A product of 124 or larger gives separation >320 at any legal gain.
    danger,other=[(a[:,None]*a>int(F(80)/F(float(g)))).astype('i8') for g in gains]
    self_hit=danger.diagonal()
    near=moment(h,self_hit[:,None])
    far=moment(h,other.diagonal())
    x=danger@h.sum(1)
    y=other@h.sum(0)
    cross=danger@h@(1-other).T
    p_near=moment(h,x[:,None],L)
    p_far=moment(h,y,L)
    # Probability of a dangerous nearer lag and a safe farther one.
    single={(True,True):moment(h,self_hit[:,None]*(1-other.diagonal())),
            (True,False):moment(h,self_hit[:,None]*(L-y),L),
            (False,True):moment(h,cross,L),
            (False,False):moment(h,x[:,None]*(L-y),L*L)}
    short=both=F(0)
    for same,mass,bias in branches(persist,d):
        short+=mass*(near if same else p_near)*(1-bias)/2
        for extra,weight,rho in branches(persist,e-d):
            fail_far=(far if same and extra else p_far)*(1-rho)
            fail_near=single[same,extra]*(1-max(bias,rho))
            both+=mass*weight*(fail_far+fail_near)/2
    return 1-((e-d)*short+(length-e)*both)/length


def branches(persist,n):
    prob=F(7,10)**n if persist else F(0)
    return [(False,1-prob,F(0)),(True,prob,F(1,7)**n)]


def best(hist):
    # Highest mass in a closed length-320 interval on integer means.
    h=np.pad(hist,(320,320))
    c=np.r_[0,np.cumsum(h)]
    return int((c[321:]-c[:-321]).max())


def window(h,d,e,persist,length=16):
    """Exact maximum for any current-frame-only forecast with both gains one."""
    L=int(h.sum())
    a,b=np.nonzero(h)
    values=Counter({(int(i*i),int(j*j)):int(h[i,j]) for i,j in zip(a,b)})
    size=1+max(max(q) for q in values)
    fa,fb=np.zeros((2,size),'i8')
    fc=np.zeros(2*size-1,'i8')
    for (i,j),freq in values.items():
        fa[i]+=freq
        fb[j]+=freq
        fc[i+j]+=freq
    # Distant and near delayed frames drawn independently.
    independent=np.zeros_like(fc)
    for i in np.flatnonzero(fa):
        independent[i:i+size]+=fa[i]*fb
    c,d0=(7**d,10**d) if persist else (0,1)
    r,s=(7**(e-d),10**(e-d)) if persist else (0,1)
    loc=(d0-c)*(s-r)*independent+(d0-c)*r*L*fc
    short=full=0
    for (i,j),freq in values.items():
        t=(d0-c)*fa
        t[i]+=c*L
        short+=freq*best(t)
        m=loc.copy()
        m[i:i+size]+=c*(s-r)*L*fb
        m[i+j]+=c*r*L**2
        assert m.sum()==d0*s*L**2
        full+=freq*best(m)
    return (d+(e-d)*F(short,d0*L**2)+(length-e)*F(full,d0*s*L**3))/length


def limits(u,v,d,e):
    if d>e:
        return limits(v,u,e,d)
    if not 1<=d<e<=4:
        raise ValueError('lags')
    rows={}
    h=spectrum(u,v)
    for name,fn in (('motion_sign_invariant',motion),('window_current_only_unit_gain',window)):
        iid,sticky=(fn(h,d,e,x) for x in (False,True))
        q=(iid+sticky)/2
        rows[name]=dict(iid=float(iid),persistent=float(sticky),mean=float(q),exact=str(q))
    return rows


def main():
    print(json.dumps(dict(witnesses=witnesses(),weak=weak_twins(),
                          example=limits(U,V,1,2),
                          cost={str(n):dict(moves=18*n,readings=8*n,settings=96*n,resets=n,requests=n)
                                for n in (3,16,32)}),sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
