"""Build independent conventional candidates from one survey. Keep all fits and releases."""
import sys
from lab.traverse import build
from .port import history,prices
from .records import read,archive,canonical,digest,require,measure
from .linear import solve,METHODS,fixed
from .links import infer,summary

PLAIN=('library',*METHODS,'known')


def emit(spec):
    v=build(**spec)
    raw=v.dump()
    return dict(raw=raw,sha=digest(raw.encode()),spec=spec,nodes=len(v.ops),cells=len(v.initial),
                units=len(v.ops)+sum(len(z[2]) for z in v.ops if z[0]=='gather'))


def reference(g,k):
    from .host import install
    h,u,s=install(g,k)
    if h=='key':
        return dict(kind=h,direction=u)
    if h=='flat':
        return dict(kind=h)
    return dict(kind=h,field=u.ravel().tolist())


def select(a,d,m,forced):
    if m=='library':
        return fixed(a,d)
    if m=='rival':
        from .rival import solve as posterior
        return posterior(a,d)
    if m=='known':
        if forced in ('lag','run'):
            return solve(a,d,'deep',forced)
        if forced=='flat':
            return dict(kind='flat'),dict(control='flat')
        # Diagnostic knows it is Key, but has no access to the direction.
        options=[j for j in range(4) if all(abs(t)==1+int(c==j)
                  for w,y in zip(a,d) for c,t in zip(w[1:],y))]
        return dict(kind='key',direction=options[0]),dict(allowed=options)
    return solve(a,d,m)


def unit(t,stage):
    x,y=t['x'],t['y']
    history(x,y,32)
    require(t['sha']==digest(canonical([x,y])) and t['prices']=={str(n):prices(n) for n in (16,32)},'paid')
    arms,log={},{}
    forced=None
    if stage=='plain':
        truth=reference(t['g'],t['k'])
        forced=truth['kind']
        for m,spec in [('flat',dict(kind='flat')),('oracle',truth)]:
            v,c=measure(emit,spec)
            arms[m]=dict(v,cost=c)
    else:
        require(stage=='rival','stage')
    for n,tag in [(16,''),(32,'-cold')]:
        a,d=x[:n],y[:n]
        h=summary(infer(a,d))
        info=dict(prefix=digest(canonical([a,d])),modes=h)
        for m in (PLAIN if stage=='plain' else ('rival',)):
            (spec,notes),fee=measure(select,a,d,m,forced if m=='known' else None)
            v,c=measure(emit,spec)
            bill=dict(cpu=fee['cpu']+c['cpu'],wall=fee['wall']+c['wall'],kib=max(fee['kib'],c['kib']))
            arms[m+tag]=dict(v,fit=fee,emission=c,cost=bill)
            info[m]=notes
        log[str(n)]=info
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,log=log)


def replay(t,old,stage):
    v,c=measure(unit,t,stage)
    require(canonical(v['log'])==canonical(old['log']),'steps')
    require(v['arms'].keys()==old['arms'].keys(),'membership')
    for m in v['arms']:
        require(v['arms'][m]['raw']==old['arms'][m]['raw'],'program')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=c,actions=0,
                steps=digest(canonical(v['log'])),released={k:a['sha'] for k,a in v['arms'].items()})


if __name__=='__main__':
    stage=sys.argv[1]
    for b in sys.argv[2:]:
        tapes=read('tapes-'+b)
        if stage.startswith('again-'):
            old=read(stage[6:]+'-'+b)
            archive(stage+'-'+b,lambda g,k:replay(tapes[g,k],old[g,k],stage[6:]))
        else:
            archive(stage+'-'+b,lambda g,k:unit(tapes[g,k],stage))
