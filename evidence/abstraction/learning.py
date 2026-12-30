"""Generic ranking and acquisition controls. No scientific source imports."""
import numpy as np
from induced import Bank,values,offers,fit,use
from exact import prospective

class Linear:
    def __init__(self,coef):self.w=np.asarray(coef)
    def predict(self,f):return f@self.w[:-1]+self.w[-1]

def regress(xs,ys):
    x=np.vstack(xs)
    x=np.column_stack([x,np.ones(len(x))])
    return Linear(np.linalg.solve(x.T@x+np.eye(x.shape[1])*.25,x.T@np.concatenate(ys)))

def choose(b,t,y,writer):
    f,p,h=b.data(t,y)
    return int(writer.predict(f).argmax()),h

def blind_features(x,t):
    # Geometry only, including distances to the paid measurements.
    u=np.array([[len(z)/16,z.mean()/7,z.std()/7,z.max()/7,z.min()/7,
                 np.mean(abs(np.diff(z,axis=0)))/7,*list(z.mean(0)/7)] for z in x])
    diff=np.linalg.norm(u[:,None]-u[t],axis=2)
    return np.column_stack([u,diff.mean(1),diff.min(1),np.full(len(u),len(t)/32)])

def practice(progs):
    stats=[];quality=[];cases=[]
    for seed in range(200,440):
        rng=np.random.default_rng(seed)
        x=offers(rng,64,2,5)
        test=offers(rng,64,6,16)
        b=Bank(x,progs)
        s=values(test,progs)[0]
        source=int(rng.integers(len(progs)))
        flip=int(rng.integers(2))
        y,truth=b.s[source]^flip,s[source]^flip
        if seed<360:
            t=np.arange((8,11,14,16,32)[seed%5])
            f,_,h=b.data(t,y[t])
            stats.append(f)
            quality.append((use(s,h)==truth).mean(1))
        else:cases.append((b,s,y,truth,rng))
    writer=regress(stats,quality)
    features=[];rewards=[]
    for b,s,y,truth,rng in cases:
        t=list(range(8))
        def fitness(a):
            j,h=choose(b,a,y[a],writer)
            return (h[j,s[j]]==truth).mean()
        for _ in range(8):
            stop=fitness(t)
            alts=rng.choice(np.setdiff1d(np.arange(64),t),6,replace=False)
            features.append(blind_features(b.x,t)[alts])
            rewards.append(np.array([fitness(t+[int(k)])-stop for k in alts]))
            t.append(int(alts[0]))
    return writer,regress(features,rewards)

def investigate(b,writer,blind,method,read):
    t=list(range(8));y=np.array([read(i) for i in t])
    record=[]
    for _ in range(8):
        avail=np.setdiff1d(np.arange(64),t)
        plan=None
        if method=='planned':
            plan=prospective(b,t,y,writer,force=True)
            a=plan.offer
            entry=next(v for v in plan.options if v[0]==a)
            before=plan.current
        else:
            before,_=choose(b,t,y,writer)
            if method=='passive':a=int(avail[0])
            elif method=='blind':a=int(avail[blind.predict(blind_features(b.x,t)[avail]).argmax()])
            elif method=='split':
                f,p,h=b.data(t,y)
                votes=np.unique(p[f[:,0]==f[:,0].max()],axis=0).mean(0)
                a=int(avail[abs(votes[avail]-.5).argmin()])
            else:raise ValueError(method)
            entry=None
        val=read(a)
        t.append(a)
        y=np.append(y,val)
        after,_=choose(b,t,y,writer)
        if plan:assert entry[2+val]==after
        record.append([before,a,entry,val,after])
    return t,record
