"""Client-side checks for the swatch port."""
from council.records import require

OPEN=[[0]*32,[1]*32]


def word(x,j):
    require(type(x) is list and len(x)==32 and type(j) is int and 0<=j<32 and
            all(type(k) is int and 0<=k<64 for k in x) and (j>=2 or x==OPEN[j]),'order')


def valid(spec):
    m,p=spec
    require(type(m) is int and 0<=m<4 and type(p) is list and all(type(i) is int for i in p),
            'candidate')
    require(p==[] if m<2 else sorted(p)==list(range(64)),'features')
