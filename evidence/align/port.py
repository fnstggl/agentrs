"""Public order, reply and deployment formats."""
from itertools import combinations
from council.records import require

OPEN=[[k]*12 for k in (0,1)]
PAIRS=list(combinations(range(10),2))


def word(w,i):
    require(type(i) is int and 0<=i<32 and type(w) is list and len(w)==12 and
            all(type(j) is int and 0<=j<10 for j in w) and (i>=2 or w==OPEN[i]),'order')


def history(x,y):
    require(type(x) is type(y) is list and len(x)==len(y)<=32,'prefix')
    for i,(w,r) in enumerate(zip(x,y,strict=True)):
        word(w,i)
        require(type(r) is list and len(r)==12 and
                all(type(j) is int and -9<=j<=9 for j in r),'reply')


def specification(s):
    require(type(s) is list and len(s)==2,'program')
    fees,p=s
    if type(fees) is int:
        require(0<=fees<10 and p==[],'current stroke')
    else:
        require(type(fees) is type(p) is list and len(fees)==len(p)==8 and
                all(type(j) is int and j in (0,1) for j in fees) and
                all(type(j) is int and 0<=j<len(PAIRS) for j in p),'stages')
