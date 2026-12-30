from core import *
import time

def tree(r,d):
    if not d:return int(r.integers(8))
    l=int(r.integers(d))
    return join(int(r.integers(6)),tree(r,l),tree(r,d-1-l))

def examples(seed,n):
    r=np.random.default_rng(seed)
    X,Y=[],[]
    calls=nodes=rejects=0
    for i in range(n):
        d=int(r.integers(3,8))
        p=tree(r,d)
        x=r.integers(0,256,(64,8),dtype=np.int16)
        y=run(p,x)
        calls+=len(x)
        if y.std()<5 or np.any((x==y[:,None]).all(0)):
            rejects+=1
            continue
        # Labels are counterfactual parent accuracy on 32 new measurements.
        # Intervene on an unfinished computation. Local agreement alone
        # receives no reward when removing the computation changes nothing.
        h=sorted(parts(p)-{p},key=str)
        if not h:
            rejects+=1
            continue
        s=h[r.integers(len(h))]
        items=[s]+[tree(r,cost(s)) for _ in range(10)]
        if isinstance(s,tuple):
            items.extend([join(k,*s[1:]) for k in OPS if k!=s[0]])
        cut=np.mean(run(replace(p,s,int(r.integers(8))),x[32:])==y[32:])
        val=[(np.mean(run(replace(p,s,u),x[32:])==y[32:])-cut) for u in items]
        slots=int(r.choice([8,12,16,24,32]))
        X.append(features(np.array([run(u,x[:slots]) for u in items]),y[:slots]))
        Y.append(val)
        nodes+=len(items)
    return np.concatenate(X),np.concatenate(Y).astype('f'),[calls,nodes,rejects]

def train(x,y,seed=148):
    r=np.random.default_rng(seed)
    mu=x.mean(0)
    sig=x.std(0)+.01
    x=(x-mu)/sig
    a,b,c,d=r.normal(size=(x.shape[1],48)).astype('f')*.16,np.zeros(48,'f'),r.normal(size=(48,1)).astype('f')*.1,np.zeros(1,'f')
    params=[a,b,c,d]
    m=[np.zeros_like(z) for z in params]
    v=[np.zeros_like(z) for z in params]
    step=0
    for epoch in range(20):
        idx=r.permutation(len(x))
        for start in range(0,len(idx),512):
            j=idx[start:start+512]
            h=np.tanh(x[j]@a+b)
            dy=(h@c+d-y[j,None])/len(j)
            dh=(dy@c.T)*(1-h*h)
            step+=1
            for w,f,s,g in zip(params,m,v,[x[j].T@dh,dh.sum(0),h.T@dy,dy.sum(0)]):
                f*=.9
                f+=.1*g
                s*=.999
                s+=.001*g*g
                w-=.004*np.sqrt(1-.999**step)/(1-.9**step)*f/(np.sqrt(s)+1e-7)
    return [mu,sig,a,b,c,d]

if __name__=='__main__':
    t=time.process_time()
    x,y,bill=examples(54518,8000)
    params=train(x,y)
    z=dict(params=[v.tolist() for v in params],train=bill)
    with open('net.json','x') as f:print(json.dumps(z,separators=(',',':')),file=f)
    a,b,checks=examples(870124,500)
    yhat=(np.tanh((a-params[0])/params[1]@params[2]+params[3])@params[4]+params[5]).ravel()
    print(json.dumps(dict(train=bill,checks=checks,correlation=np.corrcoef(yhat,b)[0,1],
        baseline=float(np.mean((b-y.mean())**2)),error=float(np.mean((b-yhat)**2)),cpu=time.process_time()-t)))
