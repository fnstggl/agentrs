"""Learn conditional predictive combinations of regression operators from query errors."""
from pathlib import Path
import sys
import time
import numpy as np
from moments import sci,broad_task
from finding_a.alt import stack

COUNTS = (32,128,512,2048,8192)
def random_task(seed,i):
    """A single random spline network family, with smooth transitions and multiplicative interactions.
    All strata mixed. No family labels. No switch or trigonometric operation.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(80,int(rng.integers(4,12))))
    d = x.shape[1]
    scale = np.exp(rng.uniform(np.log(.3),np.log(2.5)))
    h = int(rng.integers(1,6))
    centers = np.arange(-6,6+scale,scale)
    weights = rng.normal(size=(h,len(centers)))
    z = x@rng.normal(size=(d,h))/np.sqrt(d)
    funcs = np.stack([np.interp(t,centers,w) for t,w in zip(z.T,weights)],1)
    gain = rng.random()
    if rng.random() < .5:
        funcs *= x@rng.normal(size=(d,h))/np.sqrt(d)
    y = (funcs.sum(1)*np.sqrt(1-gain)/np.sqrt(h) + (x@rng.normal(size=d))*np.sqrt(gain/d))
    return x,y+.05*rng.normal(size=len(x))

def features(x,y):
    n,d=len(y),x.shape[1]
    t=x@x[:n].T/d
    r=(x*x).mean(1)
    dist=np.maximum(r[:,None]+r[:n]-2*t,0.)
    rbf=np.exp(-dist)
    u=t/np.sqrt((r[:,None]+.005)*(r[:n]+.005))
    mixed=.5*t+.25*t*t+.25*np.sqrt(rbf)
    k=np.stack([np.zeros_like(t),t,t,t*t,.5*t+.5*t*t,
                mixed,np.exp(-.25*dist),rbf,np.exp(-2*dist),np.exp(-4*dist),
                t*rbf,.5*(t+t*u),.5*(t+t*u**2),.5*(rbf+t)])
    # Diverse fixed hypotheses. The angular cases use products of inner products.
    k[1:]+=0.015
    noise=np.array([1.,.05,1.,.05,.05,.05,.05,.03,.03,.03,.03,.15,.15,.03])
    cov=k[:,:n]+np.eye(n)*noise[:,None,None]
    ch=np.linalg.cholesky(cov)
    z=np.linalg.solve(ch,np.broadcast_to(y[None,:,None],(len(k),n,1)))
    alpha=np.linalg.solve(ch.transpose(0,2,1),z)
    preds=(k[:,n:]@alpha)[:,:,0].T
    score=-np.log(np.diagonal(ch,axis1=1,axis2=2)).sum(1)-(1+n/2)*np.log1p(.5*np.sum(z*z,axis=(1,2)))
    w=np.exp(score-score.max())
    mean=preds@(w/w.sum())
    g=np.r_[1., np.tanh((score[1:]-score[0])/np.sqrt(n)),
          np.tanh((score[1:]-score.max())/np.sqrt(n)),
          np.tanh(np.log(n/d)),np.tanh(np.log(np.mean(y*y)+1e-8)),abs(y.mean())/np.sqrt(np.mean(y*y)+1e-8)]
    return preds,mean,g

def early_features(x,y):
    # Preserve the true sample budget and dimension. Only first 8 labels reach the gate.
    g = features(x[:8],y[:8])[2]
    g[-3] = np.tanh(np.log(len(y)/x.shape[1]))
    return g

def train(seed,mode,counts=COUNTS, gate='full', replay_to=None):
    rng=np.random.default_rng(seed)
    labels=0
    for i in range(max(counts)):
        s=seed*100000+i
        if mode=='random':
            x,y=random_task(s,i)
        elif mode=='broad':
            x,y,_=broad_task(s,i)
        elif mode=='original':
            x,y=sci.world(s,sci.PRACTICE[i%3])
        elif mode=='related':
            # Intentionally close cousins, chosen after seeing the two test families.
            # Soft multiplicative modulation and random piecewise-linear oscillations.
            r=np.random.default_rng(s)
            d=int(r.integers(4,12))
            x=r.normal(size=(80,d))
            a,b,c=(x@r.normal(size=(d,3))/np.sqrt(d)).T
            if i%2:
                y=(b+np.tanh(r.uniform(2,8)*a)*c)/np.sqrt(2)
            else:
                h=r.uniform(.8,2.8)
                wave=lambda z: 1.-4.*abs((z/(2*h))%1.-.5)
                y=1.2*(wave(a+h/2)+wave(b))
            y+=.05*r.normal(size=80)
        elif mode=='recurring':
            # Previously encountered families, shuffled roles unknown to the estimator.
            x,y=sci.world(s,('wave','switch')[i%2])
        else:
            raise ValueError(mode)
        n=int(rng.integers(8,32))
        p=rng.permutation(len(x))[:n+24]
        labels+=n+24
        z=x[p]
        obs=y[p[:n]]
        target=y[p[n:]]
        preds,mean,g=features(z,obs)
        if gate=='early':
            g=early_features(z,obs)
        elif gate=='blind':
            g=g[[0,-3]]
        elif gate!='full':
            raise ValueError(gate)
        a=preds[:,1:]
        if i==0:
            k=a.shape[1]
            size=len(g)*k
            gram=np.zeros((size,size))
            rhs=np.zeros(size)
            rhs0=np.zeros(size)
        # Tensor-product features, evaluated in factored form.
        rows = (g[:,None]*a[:,None,:]).reshape(len(a),-1)
        gram += (rows.T@rows)/len(a)
        rhs += np.outer(g,a.T@target).ravel()/len(a)
        rhs0 += np.outer(g,a.T@(target-mean)).ravel()/len(a)
        if i+1 in counts:
            # Exact sufficient statistics for replaying each of the first n episodes equally.
            copies=1 if replay_to is None else replay_to/(i+1)
            m=np.linalg.solve(gram + np.eye(size)*(size/10)/copies,np.column_stack((rhs,rhs0)))
            yield i+1,m.reshape(len(g),k,2),labels

def apply(fits,z,y):
    if len(y)==0:
        return {key:np.zeros(len(z)) for key in ['ensemble']+[f'{name}_{mode}' for name in fits for mode in ('direct','resid')]}
    preds,mean,g=features(z,y)
    out={'ensemble':mean}
    for name,h in fits.items():
        direct,correction=(preds[:,1:]@np.einsum('i,ijk->jk',g,h)).T
        out[f'{name}_direct']=direct
        out[f'{name}_resid']=mean+correction
    return out

if __name__=='__main__':
    seed = int(sys.argv[1])
    t=time.process_time()
    fits = {str(i):h for i,h,_ in train(seed,sys.argv[2])}
    print('fit',time.process_time()-t)
    for j,fam in enumerate(('switch','wave')):
        summary=[]
        for i in range(384):
            x,y=sci.world(726000000+10000*j+i,fam)
            out=apply(fits,np.vstack([x[:32],x[64:]]),y[:32])
            out['fixed_raw']=stack.predict({},x,np.zeros(80),np.arange(32),y[:32],'bayes')[-16:]
            summary.append([np.mean((p-y[64:])**2) for p in out.values()])
        print(fam,dict(zip(out,np.mean(summary,0).round(5).tolist())))
