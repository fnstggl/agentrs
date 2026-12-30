"""A full-writer planner for binary fresh refits. No task or scorer access."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Plan:
    current:int
    offer:int|None
    expected:float
    # handle, Pr(1), graph if zero, graph if one, predicted value
    options:tuple
    evaluations:int

def risk(slots,belief):
    """L[j,k] is unavoidable error if j is locked and k is the truth.

    Grant j its best future binary output for each slot independently
    for *each possible truth*. Never fit using an actual future answer.
    Constant truths have zero irreversibility. Returns fractional loss.
    """
    n=slots.shape[1]
    out=np.zeros((len(slots),len(belief)),dtype=float)
    for bit in [0,1]:
        pop=(slots==bit).astype(float)
        pos=pop@belief.T
        out+=np.minimum(pos,pop.sum(1,keepdims=True)-pos)
    return out/n

def prospective(bank,ids,y,critic,price=0.,force=False):
    """Predict both outcomes by the complete writer, including scratch choices.

    No callback to reveal labels. Relative value is reduction in expected
    irrecoverable loss vs keeping today's representation. It does not
    include the separate value of labels for refitting the same two slots.
    """
    ids=np.asarray(ids,dtype=int)
    y=np.asarray(y,dtype=int)
    n=len(bank.x)
    if (len(ids)!=len(y) or not len(y) or len(set(ids))!=len(ids)
        or min(ids)<0 or max(ids)>=n or not np.isin(y,[0,1]).all()
        or not np.isfinite(price) or price<0):
        raise ValueError('prefix or cost')
    f,pred,_=bank.data(ids,y)
    score=critic.predict(f)
    j=int(score.argmax())
    # A hypothesis is a predicted vector, not a program name. Each
    # distinct vector contributes once using its highest-scored witness.
    reps={}
    for k in np.argsort(-score,kind='stable'):
        reps.setdefault(pred[k].tobytes(),k)
    r=np.array(list(reps.values()))
    w=np.exp(35*(score[r]-score[j]))
    w/=w.sum()
    loss=risk(bank.s,pred[r])
    offers=np.setdiff1d(np.arange(n),ids)
    options=[]
    for a in offers:
        ids1=np.append(ids,a)
        p=.5+(2*pred[r,a]-1)*.49*np.minimum(1,9*bank.mag[r,a])
        chosen=[]
        delta=0.
        for bit,likelihood in enumerate((1-p,p)):
            # Match the actual critic over ALL candidates after this outcome.
            features,_,_=bank.data(ids1,np.append(y,bit))
            alt=int(critic.predict(features).argmax())
            chosen.append(alt)
            delta+=float((w*likelihood)@(loss[j]-loss[alt]))
        options.append((int(a),float(w@p),*chosen,delta))
    top=max(options,key=lambda row:row[-1]) if options else None
    gain=0. if top is None else top[-1]
    buy=top is not None and (force or gain>price)
    return Plan(j,top[0] if buy else None,gain,tuple(options),
                len(score)*(1+2*len(offers)))

def execute(bank,ids,y,critic,read,price=0.,force=False):
    """Single live move or stop. Read exactly once only after planning."""
    plan=prospective(bank,ids,y,critic,price,force)
    if plan.offer is None:return plan,plan.current,np.asarray(ids),np.asarray(y)
    option=next(t for t in plan.options if t[0]==plan.offer)
    reply=read(plan.offer)
    if reply not in (0,1):raise ValueError('not binary')
    ix=np.append(ids,plan.offer)
    labels=np.append(y,int(reply))
    actual=int(critic.predict(bank.data(ix,labels)[0]).argmax())
    if option[2+int(reply)]!=actual:raise ValueError('writer diverged')
    return plan,actual,ix,labels
