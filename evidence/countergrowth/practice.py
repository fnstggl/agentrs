"""Forced counterfactual training, using procedural practice only."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from grow import Bank,operands,fit,use
import time,json

def lesson(seed):
    rng=np.random.default_rng(seed)
    z=rng.uniform(0,30,(136,4))
    # Vary correlation, quantization error and wiring. Exclude the
    # nested comparison of two distances. No photos, no target feedback.
    size=rng.multinomial(8,[.25]*4)+2
    x=np.repeat(z,size,axis=1)+rng.normal(size=(136,16))*rng.uniform(.4,5)
    x=np.clip(x.round(),0,30).astype(int)[:,rng.permutation(16)]
    a,b,c,d=z.T
    left=rng.choice([a,(a+b)/2,abs(a-b),a*b/30,np.minimum(a,b),np.maximum(a,b)])
    right=rng.choice([c,(c+d)/2,np.maximum(c,d),np.minimum(c,d),c*d/30])
    y=(left>right).astype(int)^int(rng.integers(2))
    if rng.random()<.08:y=(x[:,0]>x[:,1]).astype(int)^int(rng.integers(2))
    bank=Bank(x[:72])
    a,b=operands(x[72:],bank.g,bank.expr).transpose(1,0,2)
    return bank,y,(a>b).astype(int)

def reg(x,y,seed,leaf):
    return ExtraTreesRegressor(n_estimators=24,min_samples_leaf=leaf,
            max_depth=12,random_state=seed,n_jobs=1).fit(np.vstack(x),np.concatenate(y))

def utility(j,h,s,y):
    return float((h[j][s[j]]==y[72:]).mean())

def train():
    t=time.process_time()
    samples=[];targets=[]
    for seed in range(600):
        bank,y,s=lesson(seed)
        ids=np.arange([8,10,12,14,15,16,24,32][seed%8])
        features,_,h=bank.data(ids,y[ids])
        samples.append(features)
        targets.append((use(s,h)==y[72:]).mean(1))
    critic=reg(samples,targets,10,40)
    print(json.dumps(dict(stage='writer',rows=len(np.concatenate(targets)),
                        mean=float(np.mean(targets)),cpu=time.process_time()-t)),flush=True)
    bx=[];fx=[];gain=[]
    for k in range(2):
        for seed in range(800+80*k,880+80*k):
            bank,y,s=lesson(seed)
            rng=np.random.default_rng(seed)
            ids=np.arange(8)
            for _ in range(8):
                j,h,(opts,b,f,prob,loc,ix,v)=bank.plan(ids,y[ids],critic)
                stop=utility(j,h,s,y)
                offers=rng.choice(opts,5,replace=False)
                # Second collection round includes current policies' actions.
                if k:
                    offers[0]=opts[active.predict(f[opts]).argmax()]
                    offers[1]=opts[blind.predict(b[opts]).argmax()]
                realized=[]
                for a in offers:
                    new=np.append(ids,a)
                    ff,_,hh=bank.data(new,y[new])
                    winner=int(critic.predict(ff).argmax())
                    realized.append(utility(winner,hh,s,y)-stop)
                gain.append(np.array(realized))
                bx.append(b[offers]);fx.append(f[offers])
                ids=np.append(ids,offers[0 if seed%2 else 1])
        active=reg(fx,gain,74,30)
        blind=reg(bx,gain,74,30)
        print(json.dumps(dict(stage=k,rows=len(np.concatenate(gain)),
                positive=int((np.concatenate(gain)>0).sum()),mean=float(np.mean(gain)),
                cpu=time.process_time()-t)),flush=True)
    return critic,active,blind
