"""Learn a probe's future prediction value from paired training forks."""
import numpy as np
from .discovery import candidate,Network,Space,cube,practice

def choices(space,res,ids):
    rows,out,score,z,_=res
    sig=space.sig[rows]
    P=z[np.arange(len(rows))[:,None],sig]
    # Pool exact duplicate predictive distributions before weighting.
    _,un=np.unique(np.ascontiguousarray(P).view('V'+str(8*P.shape[1])).ravel(),return_index=True)
    P=P[un]
    w=np.exp(np.clip((score[un]-score[un].max())*30,-45,0))
    w/=w.sum()
    mean=w@P
    known=(w@(abs(P)>.999999))
    disagreement=w@(P*P)-mean**2
    # Expected reduction of uncertainty on other future goals, not just the
    # selected row. Per-branch candidate votes are finite and never see truth.
    Q=(P-mean)*np.sqrt(w[:,None])
    gram=(Q@Q.T)/len(mean)
    impact=np.sum(Q*(gram@Q),axis=0)/np.maximum(.01,1-mean**2)
    dist=(space.X[:,None]!=space.X[ids]).mean(2)
    features=np.column_stack([1-mean**2,disagreement,known,impact,dist.min(1),
        dist.mean(1),np.abs(P[w.argmax()]-mean),np.std(P,axis=0),
        np.full(len(mean),len(ids)/32),np.full(len(mean),1/(1+len(un)))])
    return features,(1+mean)*.5

class Buyer:
    def __init__(self,net=None,mode='utility'):
        self.net,self.mode=net,mode

    def __call__(self,s,res,ids,y):
        F,p=choices(s,res,ids)
        if self.net is None:
            v=F[:,3].copy()
        else:
            v=self.net(F)
        v[ids]=-np.inf
        i=int(np.argmax(v))
        return i,float(p[i])

def future(s,result,q,y):
    rows,out,score,_,_=result
    j=score.argmax()
    return np.mean(out[j,s.sig[rows[j],q]]==y[q])

def fit_buyer(model,N=320,seed=729):
    rng=np.random.default_rng(seed)
    s=Space(cube(8))
    F,T=[],[]
    count=0
    for r in range(N):
        y,ids,_=practice(rng)
        ids=ids[:int(rng.integers(8,16))].tolist()
        state=candidate(s,ids,y[ids],model)
        feat,p=choices(s,state,ids)
        available=np.setdiff1d(np.arange(s.n),ids)
        moves=sorted(set([int(available[feat[available,c].argmax()]) for c in (0,1,3)]
                         +list(map(int,rng.choice(available,4,replace=False)))))
        forks=[]
        # Every branch has equally priced actions and the same continuation policy.
        for move in moves:
            a=ids+[move]
            temp=candidate(s,a,y[a],model)
            buyer=Buyer() if r<N//2 else Buyer(net)
            nxt,_=buyer(s,temp,a,y[a])
            b=a+[nxt]
            forks.append((b,candidate(s,b,y[b],model)))
        remaining=np.setdiff1d(available,np.unique([a[-2:] for a,_ in forks]))
        q=rng.choice(remaining,32,replace=False)
        base=future(s,state,q,y)
        gains=[future(s,res,q,y)-base-2*.0002*12 for _,res in forks]
        F.append(feat[moves])
        T.extend(gains)
        count+=len(ids)+2*len(moves)+len(q)
        if r==N//2-1:
            net=Network(np.vstack(F),np.asarray(T),seed,epochs=30)
    data=np.vstack(F)
    net=Network(data,np.asarray(T),seed,epochs=40)
    blank=Network(data,rng.permutation(T),seed,epochs=40)
    return Buyer(net),Buyer(blank),dict(practice=N,forks=len(T),interactions=count,
              nonzero=int(np.sum(np.abs(T)>.005)),mse=[net.curve[0],net.curve[-1]])
