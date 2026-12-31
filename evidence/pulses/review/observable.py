"""Synthetic feasibility and population bounds, with no pilot keys or development labels."""
from fractions import Fraction as F
from itertools import product
from math import erf,erfc,exp,gamma,log,pi,sqrt
from random import Random
import json
import numpy as np

MAG=tuple(range(8,33))
SGN=tuple(j*i for i in MAG for j in (1,-1))
FIRST=(1,-2,2,3,-3,4,-4,1,2,-3)
DYNAMIC=('Follow','Bridge')


def check(ok):
    if not ok:
        raise ValueError('violated certificate')


def windows():
    # Maximal possible consecutive intervals of anchor magnitudes.
    stop=0
    for a in MAG:
        n=max(x for x in MAG if 9*x*x<=11*a*a)
        if n>stop:
            yield tuple(range(a,n+1))
            stop=n


def menu():
    r=Random(864795)
    for _ in range(139):
        yield tuple(r.choice((-1,1))*r.randint(1,4) for _ in range(10))


def directions(anchors):
    z=np.asarray(list(product(anchors,SGN,SGN,SGN)),dtype='i4').T.copy()
    z//=np.gcd.reduce(z,axis=0)
    key=np.array([65**j for j in range(4)],dtype='i4')@(z+32)
    return z[:,np.unique(key,return_index=True)[1]]


def key(z,word):
    # Exact normalized signal, numerator under 2^16 and denominator <=1024.
    total=0
    prev=0
    for v in word:
        x=z[abs(v)-1]*(1 if v>0 else -1)
        total+=(x-prev)**2
        prev=x
    sq=z[0]**2
    d=np.gcd(total,sq)
    return ((total//d)<<11)+(sq//d)


def certify(anchors):
    z=directions(anchors)
    _,g=np.unique(key(z,FIRST),return_inverse=True)
    sizes=np.bincount(g)
    out=dict(anchors=anchors,directions=len(g),first=len(sizes),largest=int(sizes.max()))
    for j,w in enumerate(menu(),1):
        joint=(g.astype('i8')<<28)+key(z,w)
        idx=np.argsort(joint)
        bad=g[idx[1:][np.diff(joint[idx])==0]]
        if not len(bad):
            return dict(**out,menu_needed=j)
        retain=np.isin(g,bad)
        z,g=z[:,retain],g[retain]
    raise ValueError('unresolved bucket')


def energy(law,weights,word):
    state=[0,0]
    cost=0
    for token in word:
        track=token>>5
        x=weights[token%16]*(-1 if token&16 else 1)
        old=state[track^(law=='Bridge')] if law in DYNAMIC else 0
        cost+=(x-old)**2
        state[track]=x
    return cost


def pack(letters,channels,law):
    return [channels[abs(q)-1]+16*(q<0)+32*((law=='Bridge') and (i%2))
            for i,q in enumerate(letters)]


def clean_strategy(ask):
    """Ideal exact-rational readings only. Returns an integer model, scale and full tape."""
    tape=[]
    def get(word):
        check(len(word)<=10 and all(type(t) is int and 0<=t<64 for t in word))
        y=F(ask(word))
        tape.append((word,y))
        return y
    base=get([])
    one=get([0])-base
    amp=abs(1024*one)
    mode=(get([0]+[48]*9)-base)/one
    if mode==10:
        high=amp>128
        anchor=24 if high else 8
        value=((get(list(range(1,8)))-base)/one*anchor**2-7*64)/512
        check(value.denominator==1 and 0<=value<=7)
        rotation=15-int(value) if high else int(value)
        law='Rotate' if rotation else ('Plain' if base>0 else 'Invert')
        weights=[8 if (i+rotation)%16<8 else 24 for i in range(16)]
    else:
        check(mode in (2,37))
        law='Follow' if mode==2 else 'Bridge'
        anchors=[a for a in MAG if 9*a*a<=10*amp<=11*a*a]
        check(anchors)
        z=directions(anchors)
        primary=key(z,FIRST)
        ratios=[F(1)]
        for start in range(1,16,3):
            channels=[0,start,start+1,start+2]
            def observe(letters):
                u=(get(pack(letters,channels,law))-base)/one
                return (u.numerator<<11)+u.denominator
            options=z[:,primary==observe(FIRST)]
            for w in menu():
                values=key(options,w)
                if len(np.unique(values))==len(values):
                    break
            else:
                raise ValueError('unresolved triple')
            sole=options[:,values==observe(w)]
            check(sole.shape==(4,1))
            ratios.extend(F(int(t),int(sole[0,0])) for t in sole[1:,0])
        anchor=next(a for a in anchors if all(a*q in SGN for q in ratios))
        weights=[int(q*anchor) for q in ratios]
    excitation=pack([1,-1]*5,[int(np.argmax(np.abs(weights)))],law)
    while len(tape)<32:
        get(excitation)
    return law,weights,amp/anchor**2,tape


def synthetic(law,weights,slope,sign):
    def ask(word):
        return sign*(43+slope*energy(law,weights,word)/1024)
    inferred,v,rate,tape=clean_strategy(ask)
    check(inferred==law and len(tape)==32 and F(9,10)<=rate<=F(11,10))
    check(all(rate*energy(law,v,w)==slope*energy(law,weights,w) for w,_ in tape))
    if law in DYNAMIC:
        check(all(v[0]*q==r*weights[0] for q,r in zip(weights,v)))
    else:
        check(v==weights)
    return [sum(len(w)+2 for w,_ in tape[:n]) for n in (16,32)]


def fixtures():
    costs=[]
    for law in DYNAMIC:
        for j in (8,17,29,32):
            w=[j]+[(-1)**i*(8+(7*i)%25) for i in range(1,16)]
            costs.append(synthetic(law,w,F(9 if j%2 else 11,10),(-1)**j))
    for r in range(16):
        w=[8 if (i+r)%16<8 else 24 for i in range(16)]
        for sign in (-1,1):
            k='Rotate' if r else ('Plain' if sign==1 else 'Invert')
            costs.append(synthetic(k,w,F(21,20),sign))
    return dict(tasks=len(costs),maximum=[max(v) for v in zip(*costs)])


def collisions():
    w=[32]*16
    out={}
    for law in DYNAMIC:
        other=32 if law=='Bridge' else 0
        pair=[[0],[16]]
        check(energy(law,w,pair[0])==energy(law,w,pair[1]))
        delay=[energy(law,w,q+[other]*11)//1024 for q in pair]
        check(delay==[1,45 if law=='Bridge' else 5])
        z=w.copy()
        z[1]*=-1
        masked=[0,1+other,16]
        check(energy(law,z,masked)==energy(law,w,masked)==5*1024)
        reveal=[energy(law,a,masked[:2])//1024 for a in (w,z)]
        check(reveal==[1,5])
        out[law]=dict(delay=delay,unmasked=reveal)
    goal=[energy(k,w,[0]*12)//1024 for k in DYNAMIC]
    check(goal==[1,12])
    return dict(**out,law_goal=goal)


def success_limit(scale):
    # Condition on display and on the uninformative opening noise.
    a,b=3.75,2.75
    logvol=log((15/16)*scale/.14+2*b)+14*log((37-1/16)*scale/.14+2*a)
    unit=pi**7.5/gamma(8.5)
    r=exp((logvol-log(unit)-log(50**16//2))/15)
    t=r*r/2
    cdf=erf(sqrt(t))
    for n in range(7):
        s=n+.5
        cdf-=t**s*exp(-t)/gamma(s+1)
    return cdf+1-erf(a/sqrt(2))**14*erf(b/sqrt(2))


def noise_limits():
    r=F(1861,1985)
    delta=F(1921,1985)
    for u,v in product((30,31),repeat=2):
        for sign in (1,-1):
            check(abs((u+sign*v)**2-r*((u+1)+sign*(v+1))**2)<=4*delta)
        check(abs(u*u-r*(u+1)**2)<=delta)
    def error(n):
        return .5*erfc(float(delta)/1024*sqrt(1+37**2*(n-2))/(2*.14*sqrt(2)))
    return dict(exact_upper_16=success_limit(1.1),
                exact_average_upper_16=sum(success_limit(.9+.2*j/1000) for j in range(1,1001))/1000,
                two_site_error_lower=[error(n) for n in (16,32)],max_goal_gap=float(delta*61/1024))


def run():
    rows=[certify(anchors) for anchors in windows()]
    u=F(1,16)
    bias=F(61,10)*u/(1+(37*u)**2/2)
    return dict(windows=rows,examples=fixtures(),noisy=noise_limits(),aliases=collisions(),
                ideal_ridge_bound=float(bias),maximum_signal=61*1024)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
