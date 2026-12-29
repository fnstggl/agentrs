"""All controls see the same console. Blind scripts commit their actions at reset."""
from dataclasses import dataclass
import numpy as np
from .reader import Reader
from .schema import Decision,require
from .worlds.bench import press,READ,STOP
from .plan import Forecasts,ordinary,marginal


def association(v):
    lamp=np.asarray(dict(v.items)[v.goal.handle][1:-1])
    values=np.asarray([dict(v.items)[j][1:-1] for j in range(6)])
    return np.abs((2*values-1)@(2*lamp-1))/len(lamp)


@dataclass
class Scripts:
    prefix:np.ndarray
    gains:np.ndarray
    beta:np.ndarray

    def rank(self,v,how):
        x=association(v)
        if how=='nearest' and len(self.gains):
            d=np.sum((self.prefix-x)**2,axis=1)
            score=self.gains[d==d.min()].mean(0)
        elif how=='fitted':
            score=self.beta[0]+self.beta[1]*x
        elif how=='fixed':
            score=np.full(6,1/6)
        else:
            score=x/2
        return np.argsort(-score,kind='stable'),score


def scripts(records):
    x=np.array([u for u,v in records]).reshape(-1,6)
    y=np.array([v for u,v in records]).reshape(-1,6)
    a=np.stack([np.ones(x.size),x.ravel()],1)
    return Scripts(x,y,np.linalg.solve(a.T@a+np.eye(2),a.T@y.ravel()))


def train_scripts(seed,n,meter):
    from .conditional import actual
    from .worlds.pairs import twins
    from .deploy import Challenge
    from .oracle import support
    rows=[]
    rng=np.random.default_rng(seed)
    for i in range(n):
        pair=twins(seed+i,hidden=bool(rng.integers(2)))
        b=Challenge(pair[int(rng.integers(2))],support(pair),2)
        x=association(b.reset())
        base=actual(b,press(0),STOP)[0]
        rows.append((x,[actual(b,press(j),READ)[0]-base for j in range(6)]))
    meter.add('training',steps=14*n,fees=215*n,readings=6*n,fits=7*n,updates=1,calls=7*n)
    return scripts(rows)


class Control(Reader):
    bytes=0

    def __init__(self,method,bank,model,meter,seed):
        self.method,self.bank,self.model,self.meter,self.seed=method,bank,model,meter,seed

    def begin(self,v):
        super().begin(v)
        self.rng=np.random.default_rng(self.seed)
        self.t=0
        self.initial=v
        self.plan=[]
        self.used=0
        self.tried=set()
        if self.method in ('entropy','replan','marginal') or not v.legal:
            return
        if self.method=='random':
            self.plan=[v.legal[int(self.rng.integers(len(v.legal)))] for _ in range(v.remaining)]
            return
        order,values=self.bank.rank(v,self.method)
        prices=dict(zip(v.legal,v.prices))
        if self.method=='spread':
            # Strong blind schedule for hidden permutations. Read after adding
            # each distinct latch. The two possible drivers cannot both hide.
            order=np.argsort(-association(v),kind='stable')
        for i,j in enumerate(order):
            p=press(int(j))
            fee=(prices[p]+prices[READ])/1000
            if self.method=='spread':
                if fee>=(5-i)/30 or i>=5:
                    break
            elif values[j]<=fee:
                break
            self.plan.extend([p,READ])
            if self.method=='correlation':
                break
        self.plan=self.plan[:2*(v.remaining//2)]

    def choose(self,v):
        if self.method=='replan':
            # Recondition the learned dynamics on each visible state.
            # Keep the real initial setting when simulating resets.
            planner=Forecasts(self.model,v,self.rng,count=1)
            from dataclasses import replace
            root=tuple(dict(self.initial.items)[j][-1] for j in range(6))
            planner.root=tuple((p,j,replace(s,initial=root)) for p,j,s in planner.root)
            from .cost import Meter
            work=Meter()
            res=ordinary(planner,work,beam=8,horizon=min(2,v.remaining),cap=50000-self.used)
            self.used+=work.bill().simulations
            self.meter.rows.extend(work.rows)
            a=res.ranked[0][0]
        elif self.method=='marginal':
            a=marginal(v)
        elif self.method=='entropy':
            possible=[(j,b) for j in range(6) for b in (0,1)
                      if all(((x>>j)&1)^b==y for x,y in self.data)]
            items=dict(v.items)
            gain=0.
            a=STOP
            prices=dict(zip(v.legal,v.prices))
            if len(possible)>1:
                # Minimize expected posterior entropy with a uniform prior.
                # After a failed attempt allow other actuators to move the inputs.
                for q in [READ]+[press(j) for j in range(6) if j not in self.tried and v.remaining>1]:
                    fraction=np.mean([items[j][-1]^b^int(q==press(j)) for j,b in possible])
                    h=sum(-p*np.log2(p) for p in (fraction,1-fraction) if p>0)
                    score=h/2-(prices[READ]+(prices[q] if q!=READ else 0))/1000
                    if score>gain:
                        gain,a=score,q
                if a==STOP and v.remaining>1 and len(self.tried)<6 and prices[READ]<150:
                    a=press(min(set(range(6))-self.tried))
        else:
            a=self.plan[self.t] if self.t<len(self.plan) else STOP
        self.t+=1
        if a[0]==0:
            self.tried.add(a[1][0])
        require(a in v.legal)
        return Decision(a,((.5,),)*len(v.legal)),[float(x==a) for x in v.legal]


def suite(data,model,meter,seed):
    return {k:Control(k,data,model,meter,seed) for k in
            ('random','fixed','fitted','nearest','correlation','spread','entropy','marginal','replan')}
