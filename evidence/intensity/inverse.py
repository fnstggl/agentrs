"""Variable projection and batched damped Gauss-Newton, including wrong layouts."""
from itertools import combinations_with_replacement
import numpy as np
from .port import sensors,BASE,refit

ATOM=[(0,0)]+[(m,d) for m in (1,2,3) for d in range(1,5)]
FAMILY=[((0,0),(0,0))]
FAMILY+=[((1,d),(1,e)) for d in range(1,5) for e in range(d+1,5)]
FAMILY+=[((2,d),(3,e)) for d in range(1,5) for e in range(1,5) if d!=e]
ALL=FAMILY+[p for p in combinations_with_replacement(ATOM,2) if p not in FAMILY]


def matrices(x,layouts):
    u=sensors(x).astype(float)
    buf={0:np.zeros_like(u)}
    for t in range(1,5):
        buf[t]=np.pad(u[:,:-t],((0,0),(t,0),(0,0)))
    lag=np.array(layouts)
    pairs=[a for z in layouts for a in z]
    delayed=np.array([buf[t] for _,t in pairs]).reshape(len(layouts),2,-1,12)
    pre=(lag[:,:,0]==3)*1.-(lag[:,:,0]==2)
    return (u.reshape(1,1,-1,12)+pre[:,:,None,None]*delayed,
            delayed*(lag[:,:,0]==1)[:,:,None,None])


def features(x,sp):
    a,b=matrices(x,[[z[:2] for z in sp]])
    w=np.array([z[2] for z in sp])[:,:,None]
    return ((a@w)**2+(b@w)**2)[0,:,:,0].T


def responses(a,b,w,jac=False):
    y=a@w[...,None]
    z=b@w[...,None]
    p=(y*y+z*z)[...,0].sum(axis=1)
    if jac:
        grad=2*(y*a+z*b)
        return p,np.concatenate((grad[:,0],grad[:,1]),axis=-1)
    return p


def spectral(a,b,v):
    c=v[None,None,:,None]/len(v)
    h=a.swapaxes(-1,-2)@(a*c)+b.swapaxes(-1,-2)@(b*c)
    vec=np.linalg.eigh(h)[1]
    w=vec[:,:,:,-1].copy()
    same=abs((w[:,0]*w[:,1]).sum(axis=-1))>.8
    w[same,1]=vec[same,1,:,-2]
    return w*16


def fit(x,y,layouts=FAMILY,starts=4,steps=18,seed=3492):
    # Absorb sqrt(gain) into each loading. Profile out a constant each step.
    a,b=matrices(x,layouts)
    r=np.random.default_rng(seed+len(x))
    y=np.ravel(y)
    sign=1 if y.mean()>=0 else -1
    target=sign*y
    v=target-target.mean()
    ini=spectral(a,b,v)
    initial=np.stack([ini]+[r.normal(0,4.5,ini.shape) for _ in range(starts-1)])
    w=initial.reshape(-1,2,12)
    a,b=(np.tile(q,(starts,1,1,1)) for q in (a,b))
    damping=np.ones(len(w))*.06
    path=[]
    for j in range(steps):
        p,g=responses(a,b,w,True)
        err=p-target
        err-=err.mean(axis=1,keepdims=True)
        g-=g.mean(axis=1,keepdims=True)
        gg=g.transpose(0,2,1)
        mat=gg@g
        rhs=gg@err[:,:,None]
        lam=damping*mat.trace(axis1=1,axis2=2)/24+10
        mat[:,np.arange(24),np.arange(24)]+=lam[:,None]
        delta=np.linalg.solve(mat,rhs).reshape(w.shape)
        trial=np.clip(w-delta,-10,10)
        t=responses(a,b,trial)-target
        t-=t.mean(axis=1,keepdims=True)
        err2=(err*err).sum(1)
        new=(t*t).sum(1)
        good=new<err2
        damping=np.where(good,np.maximum(.0001,damping*.4),np.minimum(10,damping*5))
        w[good]=trial[good]
        path.append([int(good.sum()),float(min(err2.min(),new.min()))])
    p=responses(a,b,w)
    offset=(target-p).mean(1)
    err=p+offset[:,None]-target
    loss=(err*err).sum(1)
    return dict(w=w,loss=loss,path=path,offset=offset,sign=sign,layouts=list(layouts)*starts)


def integer(w):
    scale=np.linspace(.75,1.25,101)
    z=(w[:,None,:]*scale[None,:,None])
    a=np.rint(z).clip(-8,8)
    i=((z-a)**2).sum(-1).argmin(axis=1)
    return a[np.arange(len(w)),i].astype(int)


def specs(pool):
    weights=integer(pool['w'].reshape(-1,12)).reshape(-1,2,12)
    return [[[int(m),int(d),w.tolist()] for (m,d),w in zip(p,v)] for p,v in zip(pool['layouts'],weights)]


def losses(f,y):
    # Variable projection for candidates with two columns. Center out the intercept.
    v=np.ravel(y)
    v=v-v.mean()
    f=f-f.mean(axis=1,keepdims=True)
    t=f.transpose(0,2,1)
    h=(np.linalg.pinv(t@f,rcond=1e-12)@(t@v)[...,None])[...,0]
    e=(f@h[:,:,None])[:,:,0]-v
    return (e*e).sum(1)


def polish(x,y,sp,rounds=3):
    a,b=matrices(x,[[z[:2] for z in sp]])
    w=np.array([z[2] for z in sp],int)
    path=[]
    for j in range(rounds):
        changed=0
        for side,i in np.ndindex(2,12):
            z=np.tile(w,(17,1,1))
            z[:,side,i]=np.arange(-8,9)
            f=((a@z[...,None])**2+(b@z[...,None])**2)[...,0].transpose(0,2,1)
            cost=losses(f,y)
            choice=int(cost.argmin())
            if cost[choice]<cost[8+w[side,i]]-1e-6:
                w[side,i]=choice-8
                changed+=1
        path.append([changed,float(cost.min())])
        if not changed:
            break
    return [[m,d,row.tolist()] for (m,d,_),row in zip(sp,w)],path


def score(x,y,sp):
    return refit(features(x,sp),y)['sse']


def conventional(x,y,layouts=FAMILY,starts=5,steps=20):
    z=fit(x,y,layouts,starts,steps)
    s=specs(z)
    # Keep an explicit starting hypothesis throughout, even for the pooled search.
    order=np.argsort(z['loss'],kind='stable').tolist()
    choices=[i for j,i in enumerate(order) if j<6 or z['layouts'][i]==FAMILY[0]]
    table=[]
    for i in choices:
        q,trace=polish(x,y,s[i])
        table.append(dict(i=i,candidate=s[i],sp=q,trace=trace,loss=score(x,y,q)))
    base=score(x,y,BASE)
    def select(rows):
        best=min(rows,key=lambda u:u['loss'])
        # Reject 24 extra coefficients unless they explain more than a BIC penalty.
        keep=base<=best['loss']+24*np.log(np.size(y))*160**2
        return BASE if keep else best['sp']
    pick=select(table)
    rebind=select([r for r in table if z['layouts'][r['i']]==FAMILY[0]])
    return dict(best=pick,flat=rebind,raw=s[order[0]],unguarded=min(table,key=lambda u:u['loss'])['sp'],
                table=table,base=base,loss=z['loss'].tolist(),path=z['path'])
