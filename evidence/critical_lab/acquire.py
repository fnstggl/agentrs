"""One paid learner. Shared state is the tape and the surviving conflict graphs."""
from paths import *
from time import process_time

def logreg(x,y):
    w=np.zeros(x.shape[1])
    for _ in range(25):
        p=1/(1+np.exp(-np.clip(x@w,-30,30)))
        h=x.T@((p*(1-p))[:,None]*x)+.3*np.eye(len(w))
        w+=np.linalg.solve(h,x.T@(y-p)-.3*w)
    return w

def proposals(b,rng):
    tests=rng.integers(1,32,(6,N)).tolist()
    for _ in range(4):
        x=np.zeros(N,int)
        x[rng.choice(N,5,replace=False)]=[1,2,4,8,16]
        tests.append(x.tolist())
    # Construct a probe by placing mass specifically on a maximal term
    # not implied by the mandatory structure.
    optional=maximal(P[b.allowed&((CODE&~b.lo)!=0)])
    for i in rng.permutation(optional)[:6]:
        x=(M[i]*rng.integers(16,32,N)).tolist()
        tests.append(x)
    return tests

def evaluate(b,bank,xs):
    X=np.array(xs)
    prices=M@X.T
    predictions=np.array([prices[paths(g)].max(0) for g in bank])
    spread=predictions.std(0)
    cert=prices[paths(b.lo)].max(0)
    bound=prices[b.allowed].max(0)
    features=[]
    for i,x in enumerate(X):
        _,c=np.unique(predictions[:,i],return_counts=True)
        mass=c/c.sum()
        def delta(z):return (prices[b.allowed,i]>z).mean()
        frac=(x>0).mean()
        low=np.minimum(x[I],x[J])
        m=[1,1-mass@mass,spread[i]/31,np.log(len(c)),(bound[i]-cert[i])/64,frac,
           x.sum()/180,delta(np.median(predictions[:,i])),(low*b.free).mean()/16,
           delta(cert[i]),(predictions[:,i]==cert[i]).mean(),mass.max()]
        features.append(m)
    a=np.array(features)
    return predictions,np.column_stack((a,a[:,1:]**2,a[:,1:]*a[:,5:6]))

class Session:
    def __init__(self,tape,w,seed,amount=24):
        self.w=w
        self.rng=np.random.default_rng(seed)
        self.bank=[]
        self.attempts=self.spent=self.failed=self.draws=self.offered=0
        self.refresh(tape,amount)
    def refresh(self,tape,amount=8):
        self.tape=list(tape)
        b=self.b=Belief(tape)
        p=b.weights(self.w)
        self.draws+=amount
        self.bank=b.complete(p,self.bank,self.rng,amount)
        self.attempts+=b.attempts
        self.spent+=b.scored
        self.failed+=int(not self.bank)
        self.terms=paths(self.bank[0]) if self.bank else b.sparse()
    def offer(self):
        xs=proposals(self.b,self.rng)
        preds,F=evaluate(self.b,self.bank or [self.b.lo],xs)
        self.offered+=len(xs)
        return xs,preds,F
    def book(self):
        return [self.attempts,self.spent,self.draws,self.failed,self.offered]
    def buy(self,ask,v,rule,price=.002):
        xs,p,F=self.offer()
        if rule=='learn':score=F@v-price
        elif rule=='blind':score=F[:,[0,5,6]]@v-price
        elif rule=='disagree':score=F[:,1]
        elif rule=='coverage':score=F[:,8]
        elif rule=='cut':score=np.zeros(len(xs))
        elif rule=='random':score=np.zeros(len(xs))
        else:raise ValueError(rule)
        # Stopping expensive design takes the preset passive measurement
        # in the common 16-slot laboratory schedule.
        premium=bool(score.max()>0)
        j=int(score.argmax()) if premium else 0
        item=dict(x=xs[j],forecast=p[:,j].tolist(),values=score.tolist(),paid=premium,
                  index=j,graphs=self.bank,options=xs,terms=self.terms)
        answer=ask(xs[j])
        item['result']=answer
        self.refresh(self.tape+[(xs[j],answer)])
        return item
