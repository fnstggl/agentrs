"""Generate adjacent ambiguity cells using only declared genie values and 16 paid orders."""
import gzip,hashlib,json
import numpy as np
from pathlib import Path
from functools import lru_cache

MASS=10**12


def check(flag,msg):
    if not flag:
        raise ValueError(msg)


def rows():
    def load(kind):
        return json.loads(gzip.decompress((Path('intensity')/(kind+'-design.json.gz')).read_bytes()))
    for raw,fit in zip(load('buy'),load('refine'),strict=True):
        g,k=raw['g'],raw['k']
        check((g,k)==(fit['g'],fit['k']),'order')
        if k in ('Window','Motion'):
            # The computed 16-order peak is deterministic from the prefix.
            x,y=raw['x'][:16],raw['y'][:16]
            body=json.dumps([x,y],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            check(hashlib.sha256(body).hexdigest()==fit['logs']['16']['prefix'],'prefix')
            check(np.asarray(x).shape==np.asarray(y).shape==(16,8) and np.abs(y).max()<50000,'input')
            yield g,k,np.asarray(x),np.asarray(y),fit['arms']['refined']['sp']


def draw(g):
    rng=np.random.default_rng(g)
    w=rng.integers(-8,9,(2,12))
    lags=rng.choice(np.arange(1,5),2,replace=False)
    return w,lags,rng.uniform(.65,1.35,2),rng.uniform(-240,240),1-2*int(rng.integers(2))


def goals(g):
    rng=np.random.default_rng(g+2000000)
    q=rng.integers(1,4097,(128,16))
    for j,z in enumerate(rng.random((64,15)).T,1):
        q[64:,j]=np.where(z<.4,q[64:,j-1],np.where(z<.7,4097-q[64:,j-1],q[64:,j]))
    return q


def frame(x,k,lags):
    a=np.where(x[:,:,None]==0,0,2*(((x[:,:,None]-1)>>np.arange(12))&1)-1)
    out=[]
    for j,d in enumerate(lags):
        b=np.zeros_like(a)
        b[:,d:]=a[:,:-d]
        p=a+(2*j-1)*b if k=='Motion' else a
        q=b if k=='Window' else np.zeros_like(b)
        out.append((p.reshape(-1,12).astype(float),q.reshape(-1,12).astype(float)))
    return out


def anchor(parts,y,fit,lags):
    v=np.array([next((np.array(u[2]) for u in fit if u[1]==d),np.ones(12)) for d in lags])
    phi=np.stack([(p@w)**2+(q@w)**2 for (p,q),w in zip(parts,v)],axis=1)
    c=np.linalg.lstsq(np.column_stack([phi,np.ones(len(phi))]),y,rcond=None)[0]
    scales=np.sqrt(np.clip(c[:2],.65,1.35))
    z=v.astype(float)*scales[:,None]
    for _ in range(6):
        obs=sum((p@w)**2+(q@w)**2 for (p,q),w in zip(parts,z))
        df=np.concatenate([p*(p@w)[:,None]+q*(q@w)[:,None] for w,(p,q) in zip(z,parts)],axis=1)/80
        dw=np.linalg.solve(df.T@df+.1*np.eye(24),df.T@((y-obs)/160))
        z+=dw.reshape(2,12)
    # Quantize the conditioning convention itself to integer arithmetic.
    return np.rint(z*65536).astype(np.int64),np.floor(z/scales[:,None]).astype(np.int64)


def axis(center,first,actual,h):
    # Reveal the sign of the dot, then the pair number of each aligned entry.
    switch=1 if actual@center>=0 else -1
    w=actual*switch
    lower=first+2*((w-first)//2)
    v=lower+((np.arange(4096)[:,None]>>np.arange(12))&1)
    v=v[(np.abs(v).max(1)<=8)&((v@center>=0) if switch>0 else (v@center>0))]
    # The revealed gain offset has Jacobian one. The shifts can be arbitrary
    # deterministic functions of the hypothesis and the observed anchor.
    proj=v@center/(65536*np.maximum((v*v).sum(1),1))
    shift=np.rint(proj*proj*(1<<20)).astype(np.int64)
    pos=int(np.flatnonzero((v==w).all(1))[0])
    check(np.max(np.abs(shift))<2**34,'shift range')
    gain=h+(shift-shift[pos])/(1<<20)
    check(min(abs(gain-.65).min(),abs(gain-1.35).min())>1.e-9,'boundary')
    valid=(.65<=gain)&(gain<=1.35)
    check(valid[pos],'missing true assignment')
    return v[valid],gain[valid]


def signals(bank,parts):
    v,h=bank
    p,q=parts
    return h[:,None]*((v@p.T)**2+(v@q.T)**2)


@lru_cache(None)
def exp_bounds():
    # .990049833749 < exp(-.01) < .990049833750, by alternating expansion.
    lo=[10**240]
    hi=list(lo)
    for _ in range(40006):
        lo.append(lo[-1]*990049833749//MASS)
        hi.append((hi[-1]*990049833750+MASS-1)//MASS)
    return lo,hi


def interval(k):
    lo,hi=exp_bounds()
    return (lo[k+5] if k<40000 else 0),hi[max(0,k-4)]


def profile(left,right,top=768):
    # Rounded residuals use a unit of 1/64. Integer-valued float products
    # and sums below 2^53 are exact including all dot-product operations.
    check(max(np.abs(left).max(),np.abs(right).max())<2**22,'residual range')
    x=(left*left).sum(1)
    y=(right*right).sum(1)
    hist=np.zeros(40001,dtype=np.int64)
    shortlist=[]
    for j in range(0,len(x),128):
        e=x[j:j+128,None]+y+2*left[j:j+128]@right.T
        # A bin is 1/100 unit of normalized half-SSE.
        b=np.minimum((e/2097152).astype(np.int64),40000)
        hist+=np.bincount(b.ravel(),minlength=len(hist))
        # Stable coupled index handles equal bin values deterministically.
        key=(b<<25)+(np.arange(b.size)+j*len(y)).reshape(b.shape)
        limit=min(top,key.size)
        shortlist.extend(np.partition(key.ravel(),limit-1)[:limit].tolist())
    check(hist.sum()==len(x)*len(y),'normalizer')
    lo=hi=0
    for k in np.flatnonzero(hist):
        a,b=interval(int(k))
        lo+=a*int(hist[k])
        hi+=b*int(hist[k])
    check(lo>0,'positive density')
    remain=hi
    result=[]
    for key in sorted(shortlist)[:top]:
        u,v=divmod(key%(1<<25),len(y))
        a,b=interval(key>>25)
        remain-=b
        result.append((u,v,a*MASS//hi,(b*MASS+lo-1)//lo))
    return np.asarray(result),int(hist.sum()),min(MASS,(remain*MASS+lo-1)//lo)


def cell(g,k,x,y,fit):
    truth,lags,gain,bias,sg=draw(g)
    target=sg*y.ravel()-bias
    parts=frame(x,k,lags)
    anchor_point,first=anchor(parts,target,fit,lags)
    banks=[axis(*args) for args in zip(anchor_point,first,truth,gain,strict=True)]
    residuals=[np.rint(64*(signals(v,p)-target/2)) for v,p in zip(banks,parts)]
    table,size,tail=profile(*residuals)
    goal_parts=frame(goals(g),k,lags)
    means=np.zeros((len(table),2048))
    for j,((v,h),p) in enumerate(zip(banks,goal_parts)):
        ids=table[:,j]
        for i in range(0,len(ids),128):
            chosen=ids[i:i+128]
            means[i:i+128]+=signals((v[chosen],h[chosen]),p)
    # Bias and common reversal disappear under unrestricted affine heads.
    return table[:,2],table[:,3],np.rint(means*64).astype(np.int64),size,tail
