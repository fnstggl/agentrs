"""Common fitting path. Every input to a solver is on a paid tape."""
import sys
from . import port
from .compile import emit
from .records import canonical,digest,measure,total,require,read,archive


def package(s,w,c,prefix):
    v,b=measure(emit,s)
    return dict(v,work=w,cost=total(c,b),prefix=prefix)


def fit(x,y):
    from . import search
    port.check(x,y)
    prefix=digest(canonical([x,y]))
    out={}
    for m in ('old','library','random','simple'):
        (s,w),c=measure(search.simple,x,y,m)
        out[m]=package(s,w,c,prefix)
    for m in ('consensus','identity'):
        (s,w),c=measure(search.solve,x,y)
        out[m]=package(s,w,c,prefix)
        if m=='consensus':
            out['pooled-medoid']=package(w['medoid'],w,c,prefix)
            out['minimum']=package(w['minimum'],w,c,prefix)
    (s,w),c=measure(search.solve,x,y,80,3072,1)
    out['whole']=package(s,w,c,prefix)
    out['whole-minimum']=package(w['minimum'],w,c,prefix)
    require(out['simple']['work']['loss']==out['consensus']['work']['errors'][:24],
            'simple enumeration')
    require(out['identity']['raw']==out['consensus']['raw'] and
            out['identity']['work']==out['consensus']['work'],'inference replay')
    return out


def unit(t,fn=fit,audit='consensus'):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'transcript')
    arms={}
    for n,suffix in ((16,''),(32,'-cold')):
        out=fn(t['x'][:n],t['y'][:n])
        arms.update({k+suffix:v for k,v in out.items()})
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,audit=audit)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('buy-'+b)
        archive('base-'+b,lambda g,k:unit(t[g,k]))
