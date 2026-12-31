"""Six placements from reset. Store no information about a latent installation."""
from itertools import product
import numpy as np
from .records import require

OPEN=[[4]*6,[0,8]*3]
BASE=[0,0,0,4,4,4,0,0]
BOTTOM=[list(t)for t in product(range(3),repeat=3) if 0 in t]


def order(i,w):
    require(type(i) is int and 0<=i<32 and type(w) is list and len(w)==6 and
            all(type(q) is int and 0<=q<120 for q in w) and
            (i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x) is list and type(y) is list and 0<len(x)==len(y)<=32,'tape')
    for i,(w,h) in enumerate(zip(x,y,strict=True)):
        order(i,w)
        require(type(h) is list and len(h)==6 and
                all(type(q) is int and 1<=q<=6*(j+1)+2 for j,q in enumerate(h)),'readings')


def valid(s):
    require(type(s) is list and len(s)==2 and type(s[0]) is int and 0<=s[0]<=3 and
            type(s[1]) is list and len(s[1])==(11 if s[0] else 0),'scheme')
    for r in s[1]:
        require(type(r) is list and len(r)==8 and all(type(x) is int for x in r) and
                r[:3] in BOTTOM and all(3<=x<=5 for x in r[3:6]) and
                (s[0]!=1 or (sum(r[:3])==0 and len(set(r[3:6]))==1)) and
                all(v in ((1,2) if s[0]==3 else (0,)) for v in r[6:]),'profile')


def encode(words):
    a=np.asarray(words)
    require(a.dtype.kind=='i' and a.ndim==2 and len(a)>0 and 1<=a.shape[1]<=16 and
            (a>=0).all() and (a<120).all(),'jobs')
    return a.astype(np.int64)
