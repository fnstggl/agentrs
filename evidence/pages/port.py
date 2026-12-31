"""The public order contract and the conventional release vocabulary."""
from .records import require

OPEN=[[0]*6,[7]*6]


def order(i,w):
    require(type(i)is int and 0<=i<32 and type(w)is list and len(w)==6 and
            all(type(q)is int and 0<=q<224 for q in w) and (i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x)is list and type(y)is list and 1<=len(x)==len(y)<=32,'prefix')
    for i,(u,v)in enumerate(zip(x,y)):
        order(i,u)
        require(type(v)is list and len(v)==6 and all(type(q)is int and q in (0,1)for q in v),'response')


def valid(s):
    require(type(s)is list and len(s)==3,'spec')
    mode,b,g=s
    require(type(mode)is int and 0<=mode<=3 and type(b)is int and type(g)is list,'type')
    if mode<2:
        require(not g and ((mode==0 and b==0)or (mode==1 and 1<=b<=27)),'simple')
    else:
        require(b==0 and len(g)==4 and all(type(u)is list and len(u)==7 and
                all(type(v)is int for v in u) and u==sorted(u)for u in g) and
                sorted(g)==g and sorted(sum(g,[]))==list(range(28)),'partition')


def assignment(groups):
    v=[0]*28
    for j,u in enumerate(groups):
        for i in u:
            v[i]=j
    return v
