"""Bounded signal strength and signed rational updates in the integer VM."""
from functools import lru_cache
from bookflow.compile import Emitter
from gauge.port import spec,word
from .graph import Program,check
from .integer_batch import run


def rounded(num,den):
    check(den>0)
    q,r=divmod(abs(num),den)
    value=q+int(2*r>=den)
    return value if num>=0 else -value


@lru_cache(None)
def assimilate():
    # (u/160 + e/5) / (1 + u e/800) in 32nds.
    return tuple(rounded(32*(5*u+160*e),800+u*e)
                 for u in range(-128,129) for e in range(-4,5))


@lru_cache(None)
def transmit(r):
    return tuple(rounded(5*z*(r+e),25+r*e)
                 for z in range(-32,33) for e in range(-4,5))


def signal(c,token,gains):
    return c.gather(token,[(2*(t%2)-1)*(gains+[4])[t//4] for t in range(36)])


def build(mode,gains,r):
    spec(mode,gains,r)
    c=Emitter()
    x=c.node('input')
    s=signal(c,x,gains)
    if mode=='memoryless':
        q=c.gather(c.node('affine',s,1,4),[rounded(32*e,5) for e in range(-4,5)])
    else:
        cell=c.cell()
        last=c.read(cell)
        u=c.node('affine',last,r,0)
        where=c.add(c.node('affine',u,9,128*9+4),s)
        q=c.gather(where,assimilate())
        if mode=='flux':
            key=c.add(c.node('affine',last,9,32*9+4),s)
            z=c.gather(key,transmit(r))
            flag=c.gather(x,[(t//2)%2 for t in range(36)])
            q=c.choose(c.eq(flag,c.literal(1)),z,q)
        c.write(cell,q)
    return c.finish(q)


def execute(raw,x):
    check(type(x) is list and len(x)>0 and len(x[0]) in (8,24))
    for w in x:
        word(w,len(x[0]))
    v=Program.load(raw)
    check(v.dump()==raw)
    z=run(v,x)
    check(z.min()>=-32 and z.max()<=32)
    return z
