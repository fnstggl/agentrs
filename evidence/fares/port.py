"""Values available to investigators and conventional program parameters."""
from .records import require

OPEN=[[3]*8,[3,0]*4]


def order(i,w):
    require(type(i)is int and 0<=i<32 and type(w)is list and len(w)==8 and
            all(type(a)is int and 0<=a<96 for a in w)and(i>=2 or w==OPEN[i]),'order')


def check(x,y):
    require(type(x)is list and type(y)is list and 1<=len(x)==len(y)<=32,'prefix')
    for i,(w,p)in enumerate(zip(x,y,strict=True)):
        order(i,w)
        require(type(p)is int and abs(p)<=8,'amount')


def valid(s):
    require(type(s)is list and len(s)==3,'spec')
    m,b,g=s
    require(type(m)is int and 0<=m<=3 and type(b)is int and type(g)is list,'mode')
    if m<2:
        require(not g and ((m==0 and b==0)or (m==1 and 1<=b<=23)),'simple')
    else:
        require(b==0 and len(g)==4 and all(type(u)is list and len(u)==6 and
                all(type(v)is int for v in u) and u==sorted(u)for u in g) and
                sorted(g)==g and sorted(sum(g,[]))==list(range(24)),'partition')


def assignment(groups):
    a=[0]*24
    for i,u in enumerate(groups):
        for j in u:
            a[j]=i
    return a
