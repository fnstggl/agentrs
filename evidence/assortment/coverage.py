"""Hindsight diagnostics only. Read the archived banks after actual deployment."""
import sys
import numpy as np
from . import host,proposal,search,learn
from .records import read,archive,measure,require,digest


def assess(t,f,z):
    require(t['sha']==f['sha']==z['sha'],'history')
    _,u,y,x=search.table(t['x'],t['y'])
    q,target=host.goals(t['g'],t['k'])
    out={}
    top=learn.grammar()[1]
    for method in proposal.METHODS[:-1]:
        for n,tag in ((16,''),(32,'-cold')):
            arm=method+tag
            v=f['arms'][arm]
            mark=z['arms'][arm][str(n)]
            info=v['work']
            if info['common']:
                out[arm]=dict(common=True,quality=mark['q'])
                continue
            k=v['spec'][0]
            idx=np.frombuffer(bytes.fromhex(info['offers']),'<u2').reshape(proposal.WIDTH,6)
            yy=t['y'][:n]
            pre=search.count(u[k,:n],idx)
            losses=np.stack([np.abs(np.roll(pre,j,axis=2)-np.array(yy)[:,None]).sum((0,2))
                             for j in range(8)])
            c=losses.argmin(0)
            a=proposal.forecasts(top,q,k,idx.ravel()).reshape(len(q),len(idx),6)
            cidx=np.arange(len(q)*len(idx)).reshape(len(q),len(idx),1)
            rendered=(a+c[None,:,None])%8+cidx*8
            pred=np.bincount(rendered.ravel(),minlength=len(idx)*len(q)*8).reshape(len(q),len(idx),8)
            correct=np.minimum(pred,target[:,None]).sum((0,2))
            j=info['choice']
            require(c[j]==mark['head'] and int(correct[j])==sum(mark['strata'])
                    and pred[:,j].astype('u1').tobytes().hex()==mark['prediction'],'deployment')
            best=int(correct.argmax())
            out[arm]=dict(common=False,votes=correct.tolist(),best=best,choice=j,
                          perfect_paid=int((losses.min(0)==0).sum()),
                          heads=digest(c.astype('u1').tobytes()))
    return out


def unit(t,f,z):
    a,c=measure(assess,t,f,z)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=a,cost=c)


if __name__=='__main__':
    for b in sys.argv[1:]:
        a,f,z=[read(p+b) for p in ('buy-','proposal-','grade-proposal-')]
        archive('coverage-'+b,lambda g,k:unit(a[g,k],f[g,k],z[g,k]))
