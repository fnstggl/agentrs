"""Development trajectories. The buyer gets only public records.
Both ports use the same actor and reader. The fast batch path scores in-process.
"""
from dataclasses import dataclass
import numpy as np
from .adapter import batch
from .core import update,zero
from .heads import act,predict,forecast
from .reader import Reader
from .schema import dump,Step,require
from .judge import grade
from .deploy import Challenge
from .worlds.pairs import twins
from .port import SAMPLE,PRESS,RESET
from .oracle import support


def panel(seed,n,cap):
    rows=[]
    for i in range(seed,seed+n):
        pair=twins(i,hidden=False)
        # A separate fair draw chooses the unobserved driver.
        rng=np.random.default_rng([i,79137])
        rows.append(Challenge(pair[int(rng.integers(2))],support(pair),cap))
    return rows


def choice(w,views,memory,previous,rng=None,random=False):
    inputs=batch(views)
    h,z,_=update(w,memory,inputs,previous)
    p,_,_=act(w,h,z,inputs[-1])
    if random:
        p=inputs[-1]/inputs[-1].sum(1,keepdims=True)
    y,_=predict(w,h,z)
    if rng is None:
        idx=p.argmax(1)
    else:
        idx=(rng.random((len(p),1))>np.cumsum(p.astype(float)/p.astype(float).sum(1,keepdims=True),1)).sum(1)
    choices=[forecast(v,j,q) for v,j,q in zip(views,idx,y)]
    onehot=np.eye(9,dtype=np.float32)[idx]
    return inputs,h,p,choices,onehot


class Agent(Reader):
    bytes=0

    def __init__(self,weights):
        self.w=weights

    def begin(self,v):
        super().begin(v)
        self.memory=zero(1)
        self.last=None

    def choose(self,v):
        _,self.memory,p,d,self.last=choice(self.w,[v],self.memory,self.last)
        return d[0],p[0].tolist()


@dataclass
class Trace:
    frames:list
    quality:np.ndarray
    price:np.ndarray
    logs:list
    presses:int
    first:list
    samples:list


def collect(w,boxes,meter,rng=None,random=False,phase='training',keep=True):
    # All boards have an equal cap. Ended slots get inert inputs and zero loss.
    views=[b.reset() for b in boxes]
    n=len(boxes)
    readers=[Reader() for _ in boxes]
    for reader,v in zip(readers,views):
        reader.begin(v)
    h,last=zero(n),None
    price=np.zeros(n,int)
    logs=[[] for _ in boxes]
    frames=[]
    count=0
    first=[]
    samples=[]
    while any(v.legal for v in views):
        alive=np.array([bool(v.legal) for v in views])
        filler=views[int(alive.argmax())]
        use=[v if v.legal else filler for v in views]
        inputs,h,p,actions,a=choice(w,use,h,last,rng,random)
        target=np.zeros((n,4),np.float32)
        fees=np.zeros(n,np.float32)
        reads=resets=0
        if not frames:
            first=[d.command for d in actions]
        for i in np.where(alive)[0]:
            d=actions[i]
            v=views[i]
            d.check(v)
            if keep:
                logs[i].append(dump(d))
            # Decision and all rival forecasts have already been frozen.
            post,paid=boxes[i].step(d.command)
            s=Step(v,d,post,paid,not post.legal)
            readers[i].update(s)
            views[i]=post
            price[i]+=paid
            fees[i]=paid/1000
            op=d.command[0]
            count+=int(op==PRESS)
            reads+=int(op==SAMPLE)
            resets+=int(op==RESET)
            target[i,0]=v.items[:6]!=post.items[:6]
            target[i,1]=dict(post.items)[post.goal.handle][-1]==1
        samples.append(reads)
        meter.add(phase,steps=int(alive.sum()),fees=int(round(float(fees.sum())*1000)),
                  readings=reads,resets=resets,calls=n)
        frames.append((inputs,last,a,p.copy(),alive,fees,target))
        last=a
    quality=[]
    for b,reader,v in zip(boxes,readers,views):
        table=reader.export(v)
        b.commit(table)
        quality.append(grade(table,b.cases()))
    quality=np.array(quality)
    meter.add(phase,fits=n,calls=n)
    returns=quality.copy()
    for inputs,prev,a,p,alive,fees,target in reversed(frames):
        returns-=fees
        target[:,2]=np.clip((1+returns)/2,0,1)
        target[:,3]=quality
    return Trace(frames,quality,price,logs,count,first,samples)
