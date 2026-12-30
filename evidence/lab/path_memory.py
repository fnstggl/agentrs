"""Bounded path memory. Accelerated hypotheses and a canonical integer D01 compiler."""
from itertools import product
from functools import lru_cache
import numpy as np
from .graph import Program,check

STATIC=568
GRID=75
SIZE=1<<20


@lru_cache(None)
def dictionary():
    return tuple(product(range(6,19),range(1,7),range(1,7)))+tuple(
        (0,a,b) for a,b in product(range(1,11),repeat=2))+((-1,0,0),)


def encode(word):
    check(all(type(x) is type(p) is int and 0<=x<=24 and 1<=p<=3 for x,p in word))
    return [x+25*(p-1) for x,p in word]


@lru_cache(None)
def bounds():
    # Every state lies between two functions of the current commands.
    c,a,b=np.array(dictionary()).T
    x=np.arange(GRID)[:,None]%25
    p=1+np.arange(GRID)[:,None]//25
    low=np.where(c>0,x>=c+a*p,x-a*p)
    high=np.where(c>0,x>c-b*p,x+b*p)
    scale=np.where(c>0,1,24-a)
    return low.astype(np.int16),high.astype(np.int16),scale


def design(words):
    # Group by length to avoid implicit padding inputs in the transition.
    out=np.empty((len(words),STATIC+1))
    low,high,scale=bounds()
    groups={}
    for j,word in enumerate(words):
        groups.setdefault(len(word),[]).append(j)
    for n,ix in groups.items():
        check(0<n<=128)
        commands=np.array([encode(words[i]) for i in ix])
        value=np.zeros((len(ix),STATIC+1),np.int16)
        for token in commands.T:
            value=np.maximum(low[token],np.minimum(high[token],value))
        out[ix]=value/scale
    return out


def quantize(spec):
    terms={}
    for i,w in spec:
        check(type(i) is int and 0<=i<=STATIC and np.isfinite(w) and w>=0)
        terms[i]=terms.get(i,0.)+float(w)
    check(len(terms)<=16 and max(terms.values(),default=0.)>0)
    total=sum(terms.values())
    scale=bounds()[2]
    return [(i,int(round(SIZE*w/(scale[i]*total)))) for i,w in sorted(terms.items())
            if round(SIZE*w/(scale[i]*total))>0]


def compile_graph(spec,op='intact',target=None):
    check(op in ('intact','cut','sham'))
    nodes=[]
    def n(*args):
        nodes.append(list(args))
        return len(nodes)-1
    src=n('input')
    zero=n('constant',0)
    one=n('constant',1)
    out=zero
    cells=0
    low,high,_=bounds()
    positive=[max(0,i-64) for i in range(128)]
    for i,gain in quantize(spec):
        if i==STATIC:
            now=n('gather',src,[j%25 for j in range(GRID)])
        else:
            old=n('read',cells)
            if i==target and op!='intact':
                old=n('constant',0) if op=='cut' else n('read',cells)
            if i<468:
                on=n('gather',src,low[:,i].tolist())
                can=n('gather',src,high[:,i].tolist())
                retained=n('select',n('compare',can,one),old,zero)
                now=n('select',n('compare',on,one),one,retained)
            else:
                # q + positive(lower - q) - positive(q - upper)
                l=n('gather',src,(64+low[:,i]).tolist())
                u=n('gather',src,(64-high[:,i]).tolist())
                inc=n('gather',n('combine',l,n('affine',old,-1,0)),positive)
                dec=n('gather',n('combine',u,old),positive)
                now=n('combine',n('combine',old,inc),n('affine',dec,-1,0))
            n('write',cells,now)
            cells+=1
        out=n('combine',out,n('affine',now,gain,0))
    return Program(dict(initial=[0]*cells,nodes=nodes,out=out)).dump()
