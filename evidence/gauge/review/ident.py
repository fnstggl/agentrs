"""Exact finite checks for the noisy monitor. No installation draws or measured tapes."""
from math import comb
from fractions import Fraction
from collections import Counter
import json
if __package__:
    from . import bounds as b
else:
    import bounds as b

G=(-4,-2,2,4)

def nearest(n,d):
    return (1 if n>=0 else -1)*((2*abs(n)+d)//(2*d))

def step(mode,z,r,e):
    if mode=="m":
        return nearest(32*e,5)
    if mode=="c":
        return nearest(32*(5*r*z+160*e),800+r*e*z)
    return nearest(5*z*(r+e),25+r*e)

def weighted(mode,z,r,e):
    # Derive update by summing over hidden previous and current signs directly.
    a=t=0
    for prev in (-1,1):
        for cur in (-1,1):
            w=(32+prev*z)*(5+r*prev*cur)*(5+e*cur*(prev if mode=='x' else 1))
            t+=w
            a+=w*cur
    if mode=='m':
        a,t=e,5
    u=Fraction(32*a,t)
    rounded=int(abs(u)+Fraction(1,2))
    return -rounded if u<0 else rounded

def exact(law,r,k):
    # k strong gains including reference, signs independent by token.
    counts=Counter({0:1})
    loss=0
    hidden=0
    levels=[]
    for t in range(24):
        nxt=Counter()
        loss*=36
        hidden*=36
        assert all(counts[-z]==n for z,n in counts.items())
        for z,m in counts.items():
            for e in G:
                w=m*(k if abs(e)==4 else 9-k)
                pair=[step(mode,z,r,e) for mode in law]
                for mode,post in zip(law,pair):
                    nxt[post]+=w
                    loss+=w*abs(post-step(mode,0,r,e))
                hidden+=w*abs(pair[0]-pair[1])
        counts=+nxt
        levels.append(len(counts))
    assert sum(counts.values())==36**24
    zscale=Fraction(17,1600*24*36**24)
    return loss*zscale,hidden*zscale,max(levels)

def limits(law,r):
    data=[exact(law,r,k+1) for k in range(9)]
    return {m:dict(by_strong=[float(z[j]) for z in data],
                   mean=float(sum(v[j]*comb(8,i) for i,v in enumerate(data))/256))
            for j,m in enumerate(('memoryless','no_format'))}

def late(law,r,changed=4):
    # A direct view of the discounted axis error on an arbitrary frozen scalar.
    from functools import lru_cache
    f=lru_cache(maxsize=None)(step)
    joint=Counter({(0,0):1})
    total=Counter()
    for _ in range(24):
        d=Counter()
        for (i,j),mass in joint.items():
            for mode in law:
                for e in (-4,4):
                    x=f(mode,i,r,e)
                    d[(x,f(mode,j,r,e))]+=mass*(9-changed)
                    d[(x,f(mode,j,r,-e))]+=mass*changed
        joint=+d
        for key in total:
            total[key]*=36
        total.update(joint)
    assert sum(total.values())==24*(36**24)
    assert all(total[-i,-j]==v==total[j,i] for (i,j),v in total.items())
    points=Counter()
    for (i,j),v in total.items():
        if i:
            points[Fraction(j,i)]+=abs(i)*v
    c=0
    whole=sum(points.values())
    for z,v in sorted(points.items()):
        c+=v
        if 2*c>=whole:
            slope=max(-1,min(1,z))
            break
    loss=sum(abs(j-i*slope)*v for (i,j),v in total.items())
    return dict(slope=str(slope),states=len(total),floor=float(Fraction(17,3200)*loss/sum(total.values())))

def recovery(h):
    from math import sqrt,exp
    delta=.34*26/32
    branches=exp(-128*delta**2)+exp(-384*delta**2)
    upper=0
    center=[26]+7*[h]
    for alpha in (.4,.5,.6):
        for beta in (.34,-.34):
            if (alpha,beta)==(.5,.34):
                continue
            rho=1
            for sign in (-1,1):
                for z in center:
                    p=.5+.34*z/32*sign
                    q=alpha+beta*z/32*sign
                    rho*=sqrt(p*q)+sqrt((1-p)*(1-q))
            upper+=(abs(alpha-.5)+abs(beta-.34)*h/32)*.5*rho**16
    return dict(head=upper,wrong=branches,mae_bound=upper+branches)


def head(z,y):
    # Exact denominator 1600, head pairs in those units (slope per z).
    mass=n0=n1=0
    for a in (640,800,960):
        for b1 in (17,-17):
            p=1
            for h,t in zip(z,y,strict=True):
                q=a+b1*h
                p*=q if t else 1600-q
            mass+=p
            n0+=a*p
            n1+=b1*p
    return Fraction(n0,mass*1600),Fraction(n1*32,mass*1600)


def finite():
    pairs={}
    for r in (3,4):
        h=27+r
        gap=64
        for z in range(-32,33):
            v=[step('c',z,r,e) for e in G]
            gap=min(gap,min(j-i for i,j in zip(v,v[1:])))
            for mode in 'mcx':
                for e in G:
                    a=step(mode,z,r,e)
                    assert a==weighted(mode,z,r,e)
                    if abs(z)<=h:
                        assert abs(a)<=h
                    if mode=='x':
                        assert abs(a)<=abs(z)
        assert gap>0 and step('c',26,r,4)==step('c',h,r,4)==h
        values={z:[step(m,z,r,e) for m in 'cx' for e in G] for z in (-26,-13,13,26)}
        assert all(len(set(v))==8 for v in values.values())
        pairs[r]=dict(second=values,min_current_gap=gap,
                      joint=[step('x',i,r,-4) for i in (-26,0,26)])
    return dict(local=3*2*65*4,third=[1,7,9,13,17,21,25,29],r=pairs)


def check():
    return dict(local=finite(),calibration={h:b.calibration(h) for h in (26,30,31)},
                fresh={h:recovery(h) for h in (30,31)},
                structural={law+str(r):dict(limits=limits(law,r),late=late(law,r))
                            for r in (3,4) for law in ('cc','cx')})


if __name__=='__main__':
    print(json.dumps(check(),sort_keys=True,separators=(',',':')))
