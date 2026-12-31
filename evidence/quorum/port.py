"""Every reset receives only an initial twelve-bit mask."""
import numpy as np
from .records import require

FULL=4095
OPEN=[0,FULL]


def mask(w):
    require(type(w) is int and 0<=w<=FULL,'mask')


def order(i,w):
    mask(w)
    require(type(i) is int and 0<=i<32 and (i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x) is list and type(y) is list and 0<len(x)==len(y)<=32,'tape')
    for j,(a,b) in enumerate(zip(x,y,strict=True)):
        order(j,a)
        mask(b)


def valid(s):
    require(type(s) is list and len(s)==2 and type(s[0]) is int and 0<=s[0]<4 and
            type(s[1]) is list and len(s[1])==(12 if s[0] else 0),'body')
    for i,row in enumerate(s[1]):
        require(type(row) is list and len(row)==3 and
                all(type(j) is int and 0<=j<12 and j!=i for j in row) and
                len(set(row))==3,'sources')


def encode(words,n):
    require(type(n) is int and 1<=n<=5 and len(words)>0,'stream')
    for x in words:
        mask(x)
    a=np.full((len(words),n+2),128,dtype=np.int64)
    a[:,0]=np.array(words)%64
    a[:,1]=64+np.array(words)//64
    return a
