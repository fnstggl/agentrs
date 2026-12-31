"""Synthetic smoke test by the buyer author, separate from the purchased-order review."""
import numpy as np
import time,resource,hashlib,json
if __package__:
    from . import design as d
else:
    import design as d

def fixture(i,m):
    r=np.random.default_rng([358213,i])
    u,v=r.integers(-8,9,(2,12))
    lags=sorted(map(int,r.choice([1,2,3,4],size=2,replace=False)))
    gains=r.uniform(.65,1.35,2)
    sign=(-1)**int(r.integers(2))
    bias=r.uniform(-240,240)
    moves=[m,*lags] if m else [m,0,0]
    def truth(w):
        x=d.unpack(w)
        a=x@u
        b=x@v
        p=np.zeros_like(a)
        q=np.zeros_like(b)
        if m:
            p[:,lags[0]:]=a[:,:-lags[0]]
            q[:,lags[1]:]=b[:,:-lags[1]]
        if m==2:
            f,g=(a-p)**2,(b+q)**2
        else:
            f,g=a*a+p*p,b*b+q*q
        return (bias+gains[0]*f+gains[1]*g)*sign
    noise=r.normal(0,160,(32,8));x=[];y=[]
    def ask(word):
        z=truth([word])[0]+noise[len(x)]
        x.append(word);y.append(z.tolist());return z.tolist()
    start=time.process_time()
    data=d.design(ask)
    elapsed=time.process_time()-start
    assert len(x)==32 and x[:2]==[[0]*8,[0]*7+[4096]] and all(len(v)==8 and all(type(k)==int and 0<=k<=4096 for k in v) for v in x)
    xx=r.integers(1,4097,size=(128,16))
    p=r.random((64,15))
    for j in range(1,16):
        prev=xx[64:,j-1]
        xx[64:,j]=np.where(p[:,j-1]<.4,prev,np.where(p[:,j-1]<.7,4097-prev,xx[64:,j]))
    yy=truth(xx)
    walsh=d.unpack(x[2:8]).reshape(3,16,12)
    assert np.all(walsh.swapaxes(1,2)@walsh==16*np.eye(12))
    assert data['menu_count']==24*224 and data['steps']==4*19*6*14
    summary=[]
    for n in [16,32]:
        modes,theta,_,_=d.fit(d.unpack(x[:n]),y[:n],np.random.default_rng(61247))
        out=d.response(d.basis(d.unpack(xx),modes[:1]),theta[:1],False).reshape(-1)*160
        obs=np.ravel(y[:n])
        direction=1 if obs[15:].mean()>obs[:15].mean() else -1
        errors=np.abs(direction*out-yy.ravel())
        summary.append([modes[0].tolist(),int((errors<=160).sum()),float(errors.mean())])
    return dict(i=i,actual=moves,chosen=[k['modes'][0] for k in data['fits']],diagnostic=summary,
                sha=hashlib.sha256(json.dumps([x,y],separators=(',',':')).encode()).hexdigest(),cpu=elapsed)

if __name__=='__main__':
    cases=[fixture(i,m) for i in range(3) for m in range(3)]
    print(json.dumps(dict(cases=cases,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
