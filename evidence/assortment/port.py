"""A public intervention is an ordered sequence of three nonempty subsets."""
from .records import require


def order(i,x):
    require(type(i) is int and 0<=i<32 and type(x) is list and len(x)==3 and
            all(type(v) is int and 1<=v<=255 for v in x) and (i>1 or x==[1<<i]*3),'offer')


def check(x,y):
    require(type(x) is type(y) is list and len(x)==len(y)<=32,'transcript')
    for i,(a,b) in enumerate(zip(x,y)):
        order(i,a)
        require(type(b) is list and len(b)==8 and
                all(type(q) is int and q>=0 for q in b) and sum(b)==6,'counts')


def valid(s):
    require(type(s) is list and len(s)==2 and type(s[0]) is int and s[0] in (0,1)
            and type(s[1]) is list and len(s[1])==6,'form')
    for rank in s[1]:
        require(type(rank) is list and all(type(q) is int for q in rank)
                and sorted(rank)==list(range(8)),'ranking')
