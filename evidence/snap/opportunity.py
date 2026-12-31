"""Judge-only availability analysis. Replay each optimized decision bank."""
import sys
import numpy as np
from . import host,search,grade
from .records import require,read,measure,archive,digest


def fit(t,v,goals,n):
    x,y=t['x'][:n],t['y'][:n]
    w=v['work']
    a,e,z=search.pool(x,y,*(w[k] for k in ('chains','count','style','seed','force')))
    require(all(q==w[k] for k,q in z.items()),'proposal replay')
    require(search.unpack(a[w['index']])==v['s'],'release')
    ix,flip,weights=search.posterior(a,e,x,y)
    require(w['candidates']==ix.tolist(),'order')
    features=search.simulate(a[ix],np.vstack([u for u,_ in goals]))
    target=np.vstack([s for _,s in goals])
    q=((features^flip[:,None,None])==target).mean((1,2))
    j=int(np.flatnonzero(ix==w['index'])[0])
    best=int(q.argmax())
    forecasts=features^flip[:,None,None]
    others=forecasts!=forecasts[j]
    wrong=forecasts[j]!=target
    return dict(kept=ix.tolist(),selected=j,held=q.tolist(),actual=float(q[j]),
                correctable=int((others.any(0)&wrong).sum()),wrong=int(wrong.sum()),
                attainable=float(q[best]),attaining=best,loss=e[ix].tolist(),
                direction=flip.tolist(),fingerprint=digest(np.packbits(forecasts).tobytes()),
                tied=sum(int(i==e[ix[j]])for i in e[ix]),best_tied=float(q[e[ix]==e[ix[j]]].max()),
                all_ticks=int(features.size),replay=z['ticks'])


def examine(t,r,u):
    g,k=t['g'],t['k']
    goals=host.goals(g,k)
    out={}
    for n,suffix in ((16,''),(32,'-cold')):
        for m in ('consensus','whole'):
            label=m+suffix
            out[label]=fit(t,r['arms'][label],goals,n)
            a=u['arms'][label][str(n)]
            require(out[label]['actual']==a['hits']/3072,'independent scores')
    return out


def unit(t,r,u):
    require(t['sha']==r['sha']==u['sha'],'tape')
    v,c=measure(examine,t,r,u)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],checks=v,cost=c)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,r,u=[read(m+'-'+b)for m in ('buy','base','grade-base')]
        archive('reach-'+b,lambda g,k:unit(t[g,k],r[g,k],u[g,k]))
