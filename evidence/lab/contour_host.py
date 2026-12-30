"""Grader only. Each history has a new alphabet. No order, names or addresses in observations."""
from random import Random
from .fold_host import install,instrument

KINDS=('center','alternate','branch','keep','relabel','unsupported')

def history(s):
    g=Random(972703+s)
    enc=g.sample(range(11),11)
    dec=list(map(enc.index,range(11)))
    ops=g.sample(range(3),3)
    def calibration(i,a,b):
        return enc[instrument(ops[i],dec[a],dec[b])]
    def job(j,kind):
        seed=s*41+j
        _,start,offers,tail,ch,_=install(seed)
        w=Random(10247+seed)
        u,v,h=w.sample(range(8),3)
        a,b,c=[ch[8*i+w.randrange(8)] for i in (u,v,h)]
        if kind=='alternate':
            c=ch[ch.index(c)^7]
        def value(x):
            p,q,r=dec[x[a]],dec[x[b]],dec[x[c]]
            if kind in ('center','alternate'): return enc[sorted((p,q,r))[1]]
            if kind=='branch': return enc[max(min(p,q),r)]
            if kind=='keep': return enc[max(p,q)]
            if kind=='relabel': return 10-enc[max(p,q)]
            if kind=='unsupported': return enc[(p+q+r)//3]
            if kind=='second': return enc[min(p,q)]
            raise ValueError(kind)
        return (start,offers,tail),value,(a,b,c)
    return calibration,job

def questions(s,j,n=64):
    r=Random(79907*s+j)
    return [r.choices(range(11),k=64) for _ in range(n)]
