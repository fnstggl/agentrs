"""Conditional replacement in an unfinished two-path calculation. Prefix input only."""
import numpy as np
from . import axis,port,inverse
from .learn import estimate
from .records import require,digest,canonical
from .train import signature

ZERO=[0,0,[0]*12]


def branch(x,r,old,weights,select,atoms,rng):
    # First propose using the old partner's paid contribution as a control variate.
    a,b=axis.basis(x,atoms)
    t=r.reshape(1,1,-1)
    w=axis.relax(a,b,t)
    offers=axis.moves(w)
    f,loss,bias,gain=axis.describe(a,b,t,w,offers)
    features=f.reshape(-1,axis.WIDTH)
    shapes=np.repeat(np.asarray(atoms),offers.shape[2],axis=0)
    proposals=np.column_stack((shapes,offers.reshape(-1,12))).astype(int)
    cost=loss.ravel()
    if tuple(old[:2]) in atoms:
        j=atoms.index(tuple(old[:2]))
        aligned=w[:,j:j+1].copy()
        if aligned[0,0]@np.array(old[2])<0:
            aligned*=-1
        old_f,old_loss,*_=axis.describe(a[:,j:j+1],b[:,j:j+1],t,aligned,
                                      np.array(old[2]).reshape(1,1,1,12))
        # Relative errors must be centered on the same best offer.
        z=old_f[0,0,0].copy()
        z[1]=z[0]-features[:,0].min()
        z[2]=z[0]-f[0,j,:,0].min()
        features=np.vstack([features,z])
        proposals=np.vstack([proposals,old[:2]+old[2]])
        cost=np.append(cost,old_loss.item())
    # Canonicalize the arbitrary eigenvector sign on repeated hypotheses.
    index=np.argmax(np.abs(proposals[:,2:]),axis=1)+2
    reverse=proposals[np.arange(len(index)),index]<0
    canonicalized=proposals.copy()
    canonicalized[reverse,2:]*=-1
    unique=np.unique(canonicalized,axis=0,return_index=True)[1]
    keep=np.sort(unique)
    raw=len(proposals)
    features,cost,proposals=[z[keep] for z in (features,cost,proposals)]
    if select=='random':
        score=rng.random(len(cost))
    elif select=='loss':
        score=cost
    else:
        score=estimate(features,weights)
    j=int(score.argmin())
    least=int(cost.argmin())
    def write(i):
        m,d,*s=proposals[i].tolist()
        return [m,d,s]
    log=dict(inputs=signature(t),offers=signature(proposals,features,cost),
             scores=signature(score),raw=raw,unique=len(proposals),choice=j,
             sp=write(j),score=float(score[j]),risk=float(cost[j]),
             least=least,best=write(least),low=float(cost[least]),rank=int((cost<cost[j]).sum()))
    return log['sp'],log


def guard(x,y,sp):
    base=inverse.score(x,y,port.BASE)
    updated=inverse.score(x,y,sp)
    hold=bool(base<=updated+24*np.log(np.size(y))*160**2)
    return (port.BASE if hold else sp),dict(keep=hold,base=base,updated=updated,proposal=sp)


def solve(x,y,param,select='learn',layout=None,start=None,order=(0,1)*3):
    data=port.sensors(x)[None]
    flat=np.asarray(y).reshape(-1)
    rng=np.random.default_rng(626171+len(x))
    sp=(start or [ZERO,ZERO]).copy()
    path=[]
    for j in order:
        f=inverse.features(x,sp)
        head=port.refit(f,flat)
        residual=flat-f[:,1-j]*head['h'][2-j]
        atoms=inverse.ATOM if layout is None else [tuple(layout[j])]
        sp[j],log=branch(data,residual,sp[j],param,select,atoms,rng)
        path.append(dict(side=j,before=head,**log))
    out,info=guard(x,y,sp)
    return out,dict(path=path,read=digest(canonical([x,y])),**info)


def breadth(x,y,param):
    # Independent pooled search with the same learned scoring parameters.
    z=inverse.fit(x,y,inverse.ALL,starts=2,steps=14)
    starts=inverse.specs(z)
    options=[]
    for i in np.argsort(z['loss'],kind='stable')[:4]:
        q,l=solve(x,y,param,start=starts[i],order=(1,0)*2)
        options.append((q,l))
    pick=int(np.argmin([min(l['base'],l['updated']) for _,l in options]))
    return options[pick][0],dict(paths=[l for _,l in options],costs=z['loss'].tolist(),pick=pick)


def library(x,y):
    # Fixed directions and all 13 placements. Search both positions jointly.
    r=np.random.default_rng(771924)
    d=np.vstack((np.array([z[2] for z in port.BASE]),r.integers(-8,9,(46,12))))
    a,b=axis.basis(port.sensors(x)[None])
    wires=np.broadcast_to(d,(1,13,len(d),12))
    f=axis.response(a,b,wires)[0].transpose(0,2,1).reshape(13*len(d),-1)
    f-=f.mean(axis=1,keepdims=True)
    v=np.ravel(y)-np.mean(y)
    g=f@f.T
    proj=f@v
    den=g.diagonal()[:,None]*g.diagonal()[None,:]-g*g
    value=(g.diagonal()[None,:]*proj[:,None]**2+g.diagonal()[:,None]*proj[None,:]**2
           -2*g*proj[:,None]*proj[None,:])
    score=np.divide(value,den,out=np.zeros_like(den),where=den>1e-9)
    i,j=np.unravel_index(int(score.argmax()),score.shape)
    sp=[[*inverse.ATOM[q//len(d)],d[q%len(d)].tolist()] for q in (i,j)]
    q,log=guard(x,y,sp)
    return q,dict(entries=len(f),pairs=len(f)**2,selected=[int(i),int(j)],**log)
