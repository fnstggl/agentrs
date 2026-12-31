"""Supplied temporal family. No access to the simulator, case key or hidden goals."""
import numpy as np
from .interface import check
from .moments import matrices,estimate
from work.route import digest


def predictions(q,v):
    return (np.einsum('bi,bj->bij',v,v).reshape(len(v),-1)@q.reshape(len(q),-1).T)


def losses(z,target):
    u = z-z.mean(1,keepdims=True)
    centered = target-target.mean()
    b = (u@centered+1)/(np.einsum('bi,bi->b',u,u)+1)
    err = u*b[:,None]-centered
    return np.einsum('bi,bi->b',err,err)+(b-1)**2


def static(x,target):
    q = matrices(x,'Plain')
    values = np.array([[8 if (j+shift)%16<8 else 24 for j in range(16)]
                        for shift in range(16)])
    score = losses(predictions(q,values/32),target)
    return values,score


def leading(mat):
    eig,basis = np.linalg.eigh(mat)
    u = np.sqrt(max(eig[-1],0))*basis[:,-1]
    return np.where(u>=0,1,-1)*np.clip(np.abs(u),.25,1)


def refine(q,target,v,steps):
    # The intercept is free, so center each quadratic form and its derivative.
    centered = q-q.mean(0)
    z = target-target.mean()
    v = v.copy()
    n = len(v)
    flat = centered.reshape(-1,16)
    decay = np.full(n,.5)
    ix = np.arange(16)
    def at(a):
        jac = (a@flat.T).reshape(n,len(q),16)
        r = np.einsum('bni,bi->bn',jac,a)-z
        return np.einsum('bi,bi->b',r,r),r,2*jac
    val,res,j = at(v)
    moves = []
    for step in range(steps):
        jt = j.transpose(0,2,1)
        h = jt@j
        h[:,ix,ix] += decay[:,None]
        delta = np.linalg.solve(h,jt@res[:,:,None])[:,:,0]
        trial = (v-delta).clip(-1.05,1.05)
        new,err,b = at(trial)
        good = new<val
        moves.append(int(good.sum()))
        v[good],j[good],res[good],val[good] = trial[good],b[good],err[good],new[good]
        decay = np.where(good,decay*.45,decay*4).clip(1.e-5,1.e5)
    return v,dict(moves=moves,total=n*steps,best=float(val.min()),sha=digest(v.tobytes()))


def ranked(q,v,target):
    a = np.rint(32*v).clip(-32,32).astype(int)
    a = a*np.where(a[:,0:1]>=0,1,-1)
    val = losses(predictions(q,a/32),target)
    order = np.argsort(val,kind='stable')
    return a[order],val[order]


def refine_integer(q,v,target):
    values = v.copy()
    history = []
    for order in (range(16),reversed(range(16))):
        for j in order:
            a = values.repeat(65,axis=0)
            a[:,j] = np.tile(np.arange(-32,33),len(v))
            loss = losses(predictions(q,a/32),target).reshape(len(v),65)
            mask = loss.argmin(1)
            values[:,j] = mask-32
            history.append(float(loss.min()))
    return values,history


def proposals(q,mat,target,rng):
    def starts(n):
        return rng.choice([-1,1],size=(n,16))*rng.integers(8,33,size=(n,16))/32
    spectral = leading(mat)[None]
    random = starts(64)
    result = {}
    def retain(key,v):
        a,b = ranked(q,v,target)
        result[key] = (a[0].tolist(),float(b[0]))
        return a,b
    retain('random',random)
    retain('spectral',spectral)
    first,bill = refine(q,target,np.vstack([spectral,random[1:]]),24)
    a,loss = retain('nonlinear',first)
    _,ids = np.unique(a,axis=0,return_index=True)
    keep = a[np.sort(ids)[:8]]/32
    restart = keep[np.arange(64)%len(keep)].copy()
    flips = rng.random((64,16))<.12
    restart[flips] *= -1
    restart += rng.normal(0,.04,restart.shape)
    more,extra = refine(q,target,np.vstack([keep,restart,starts(64)]),32)
    merged = np.vstack([more,first,random,spectral])
    scored,r = ranked(q,merged,target)
    _,ids2 = np.unique(scored,axis=0,return_index=True)
    top = scored[np.sort(ids2)[:8]]
    opt,trace = refine_integer(q,top,target)
    retain('extended',np.vstack([opt,top])/32)
    return result,dict(early=bill,late=extra,integer=trace,columns=len(top)*65*32,
                       restarts=len(more),active=len(ids),distinct=len(ids2),
                       initial=float(loss[0]),before=float(r[0]))


def fit(x,y):
    check(x,y)
    sgn = 1 if y[0]>0 else -1
    target = sgn*np.asarray(y)
    direct,score = static(x,target)
    name = 'Plain' if sgn==1 else 'Invert'
    t = int(score.argmin())
    out = dict(base=(name,direct[0].tolist(),float(score[0])),
               static=('Rotate' if t else name,direct[t].tolist(),float(score[t])))
    trials = {}
    rng = np.random.default_rng(84461)
    for k in ('Follow','Bridge'):
        u,offset,evidence = estimate(x,target,k)
        models,work = proposals(matrices(x,k),u,target,rng)
        trials[k] = dict(profile=work,moment=digest(u.tobytes()),offset=offset,evidence=evidence,
                         offers=models)
        for a,(v,c) in models.items():
            if a not in out or out[a][-1]>c:
                out[a] = k,v,c
    out['protected'] = out['static'] if score[t]<=.06*len(y) else out['extended']
    return out,dict(controls=score.tolist(),trials=trials)
