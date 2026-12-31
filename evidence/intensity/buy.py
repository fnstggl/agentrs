"""Buy, commit and replay. The policy sees only the query port."""
import sys
import numpy as np
from . import host,port
from .records import require,digest,canonical,archive,read,measure,eligible,DESIGNS
from .inverse import fit,matrices,responses


def policy(name,ask):
    if name=='design':
        from .review.design import design
        return design(ask)
    require(name in DESIGNS,'design')
    r=np.random.default_rng(10535)
    x,y=[],[]
    log=[]
    for j in range(32):
        if j<2:
            w=port.OPEN[j].copy()
        elif name=='pulse':
            w=[int(r.integers(1,4097))]+[0]*7
        elif name=='uniform' or j<8:
            w=r.integers(1,4097,8).tolist()
        else:
            if j in (8,12,16,24):
                pool=fit(x,y,starts=3,steps=13)
                i=np.argsort(pool['loss'],kind='stable')[:8]
                layouts=[pool['layouts'][k] for k in i]
                v=pool['w'][i]
                bias=pool['offset'][i]
                sign=pool['sign']
                log.append(dict(n=j,layouts=layouts,w=v.tolist(),bias=bias.tolist(),sign=sign,
                                offers=[],path=pool['path'],loss=pool['loss'].tolist()))
            offer=r.integers(1,4097,(96,8))
            offer[48:,1::2]=4097-offer[48:,::2]
            pred=sign*(responses(*matrices(offer,layouts),v).reshape(len(v),96,8)+bias[:,None,None])
            values=pred.var(axis=0).sum(1)
            sel=int(values.argmax())
            w=offer[sel].tolist()
            log[-1]['offers'].append(dict(i=sel,best=float(values[sel]),second=float(np.sort(values)[-2]),
                                          forecast=pred[:,sel].tolist()))
        x.append(w.copy())
        y.append(ask(w))
    return log


def run(name,answer):
    x,y,seals=[],[],[]
    def ask(w):
        port.word(w)
        require(len(x)<32 and (len(x)>=2 or w==port.OPEN[len(x)]),'opening or cap')
        x.append(w.copy())
        seals.append(digest(canonical([x,y])))
        z=answer(len(y),w.copy())
        require(len(z)==8 and np.isfinite(z).all(),'reply')
        y.append(z.copy())
        return z.copy()
    log=policy(name,ask)
    require(len(y)==32,'short')
    return dict(x=x,y=y,sha=digest(canonical([x,y])),seals=seals,log=log)


def collect(name,g,k):
    sp,h=host.device(g,k)
    noise=host.noise(g)
    def answer(j,w):
        return (host.response(sp,h,[w])[0]+noise[j]).tolist()
    z,c=measure(run,name,answer)
    return dict(g=g,k=k,**z,cost=c,ok=eligible(c),bill=port.price(32))


def audit(name,t):
    def answer(j,w):
        require(w==t['x'][j],'choice')
        return t['y'][j]
    z,c=measure(run,name,answer)
    require(canonical({k:t[k] for k in z})==canonical(z),'buyer replay')
    return dict(g=t['g'],k=t['k'],sha=z['sha'],seal=digest(canonical(z)),cost=c,actions=0)


if __name__=='__main__':
    for name in sys.argv[1:] or DESIGNS:
        archive('buy-'+name,lambda g,k:collect(name,g,k))
        tape=read('buy-'+name)
        archive('play-'+name,lambda g,k:audit(name,tape[g,k]))
        print(name,sum(r['ok'] for r in tape.values()),max(r['cost']['cpu'] for r in tape.values()))
