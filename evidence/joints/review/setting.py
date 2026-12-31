"""Independent assembly semantics, public sampling conventions and exact price heads."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from random import Random
import hashlib
import json

GROUPS=range(340200,340208)
LAWS=('Plain','Reverse','Rewire','Mesh','Stop')
BUYERS=('blind','coverage','info','challenge')
START=[[],[0,1]]
LEVELS=(1,3,5)
HEADS=tuple((20-f,m) if reverse else (f,20-m)
            for f,m,reverse in product(LEVELS,LEVELS,(False,True)))
SETTINGS=tuple(product((0,1),repeat=4))
UNIVERSE=(1<<len(SETTINGS))-1


def require(condition,label):
    if not condition:
        raise ValueError(label)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(obj):
    data=obj if isinstance(obj,bytes) else canonical(obj)
    return hashlib.sha256(data).hexdigest()


def token(t):
    require(type(t) is int and 0<=t<88,'token')
    if t<8:
        return divmod(t,2)
    k,z=divmod(t-8,16)
    i,j=divmod(z,4)
    require(i!=j,'loop')
    return k,i,j


def validate(w,bound=6):
    require(type(w) is list and len(w)<=bound,'order length')
    for t in w:
        token(t)


def tariff(x):
    require(type(x) is list and len(x)<=32 and x[:2]==START[:len(x)],'quota')
    for w in x:
        validate(w)
    n,m=len(x),sum(map(len,x))
    joints=sum(t>=8 for w in x for t in w)
    return dict(actions=m+2*n,fields=2*m+joints,tokens=m,resets=n,requests=n)


@lru_cache(None)
def clamp(i,b):
    return sum(1<<a for a,s in enumerate(SETTINGS) if s[i]==b)


@lru_cache(None)
def joint(i,j,mask):
    return sum(1<<a for a,s in enumerate(SETTINGS) if (1<<(s[i]*2+s[j]))&mask)


def route(shift):
    if type(shift) in (int,bool):
        require(0<=shift<3,'mount shift')
        return (0,*(1+(i+shift)%3 for i in range(3)))
    require(type(shift) in (tuple,list) and len(shift)==4 and
            all(type(j) is int and 0<=j<4 for j in shift),'position-one mapping')
    return tuple(shift)


def table(shift,masks):
    mapping=route(shift)
    require(len(masks)==5 and all(type(h) is int and 0<=h<16 for h in masks),'catalog')
    acceptable=[0]*88
    for t in range(8):
        i,b=divmod(t,2)
        acceptable[t]=clamp(mapping[i] if b else i,b)
    for k,i,j in product(range(5),range(4),range(4)):
        if i!=j:
            acceptable[8+16*k+4*i+j]=joint(i,j,masks[k])
    return acceptable


def survivors(w,allowed):
    state=UNIVERSE
    for t in w:
        state &= allowed[t]
    return state


def feasible(words,shift,masks):
    allowed=table(shift,masks)
    return [int(survivors(w,allowed)!=0) for w in words]


@dataclass(frozen=True)
class Site:
    shift: int
    masks: tuple
    false_alarm: int
    miss: int
    reverse: int

    def clean(self,words):
        return feasible(words,self.shift,self.masks)

    def prices(self,words):
        only=(self.false_alarm,20-self.miss)
        if self.reverse:
            only=tuple(20-h for h in only)
        return [only[z] for z in self.clean(words)]


def site(g,law):
    require(law in LAWS,'law')
    r=Random(g)
    bits=[r.getrandbits(1) for _ in range(5)]
    stops=[r.randrange(4) for _ in range(5)]
    f,m=[1+2*r.randrange(3) for _ in range(2)]
    flip=r.getrandbits(1)
    if law=='Mesh':
        masks=tuple(6 if different else 9 for different in bits)
    elif law=='Stop':
        masks=tuple(15-(1<<v) for v in stops)
    else:
        masks=(15,)*5
    return Site(int(law=='Rewire'),masks,f,m,{'Plain':0,'Reverse':1}.get(law,flip))


def uniforms(g):
    r=Random(g+100000)
    return [r.random() for _ in range(32)]


def noisy(values,draws):
    require(len(values)<=len(draws),'uniform count')
    out=[]
    for value,u in zip(values,draws):
        a,b=u.as_integer_ratio()
        out.append(int(a*20<b*value))
    return out


def replies(g,law,words):
    return noisy(site(g,law).prices(words),uniforms(g))


def distinct(r,n):
    # Match the index selection of a small sample without replacement.
    pool=[0,1,2,3]
    take=[]
    for _ in range(n):
        i=r.randrange(len(pool))
        take.append(pool[i])
        pool[i]=pool[-1]
        pool.pop()
    return take


def candidate(r,index):
    length=3+4*(index>=128)+r.randrange(4)
    count=r.randrange(3)
    w=[i*2+r.getrandbits(1) for i in distinct(r,count)]
    while len(w)<length:
        k=r.randrange(5)
        i,j=distinct(r,2)
        w.append(8+k*16+4*i+j)
    for i in range(length-1,0,-1):
        j=r.randrange(i+1)
        w[j],w[i]=w[i],w[j]
    return w


def goals(g,paid):
    taken=set()
    r=Random(g+200000)
    discarded=[0,0]
    def draw(i,phase):
        while True:
            q=candidate(r,i)
            validate(q,10)
            if tuple(q) not in taken:
                taken.add(tuple(q))
                return q
            discarded[phase]+=1
    initial=[draw(j,0) for j in range(256)]
    excluded=[i for i,w in enumerate(initial) if tuple(w) in paid]
    taken.update(paid)
    final=initial.copy()
    for i in excluded:
        final[i]=draw(i,1)
    require(len(set(map(tuple,final)))==256 and not set(map(tuple,final))&paid,'exclusion')
    return initial,excluded,final,discarded


def sufficient(z,y):
    require(len(z)==len(y) and all(type(v) is int and v in (0,1)
            for a in (z,y) for v in a),'binary fit')
    n=[0,0,0,0]
    for a,b in zip(z,y):
        n[2*a+b]+=1
    return tuple(n)


@lru_cache(None)
def integrate(n):
    # Every likelihood has the same denominator 20**N. Keep integers
    # through the posterior ratio, including complementary display cases.
    mass=[]
    for p0,p1 in HEADS:
        powers=(20-p0,p0,20-p1,p1)
        score=1
        for count,value in zip(n,powers):
            score*=value**count
        mass.append(score)
    den=sum(mass)*20
    return tuple(Fraction(sum(scale*p for scale,p in zip(mass,column)),den)
                 for column in zip(*HEADS))


def head(z,y):
    return integrate(sufficient(z,y))


def quality(coeff,z,target):
    require(len(z)==len(target)==256 and all(t in (0,1) for t in z) and
            all(type(q) is int and 0<=q<=20 for q in target),'objective')
    # Use the least common denominator of the two posterior probabilities and the targets.
    from math import lcm
    d=lcm(20,*[p.denominator for p in coeff])
    levels=[int(q*d) for q in coeff]
    errors=[(levels[t]-(d//20)*p)**2 for t,p in zip(z,target)]
    short=sum(errors[:128])
    long=sum(errors[128:])
    den=128*d*d
    return (Fraction(2*den-short-long,2*den),Fraction(den-long,den),
            Fraction(den-short,den))
