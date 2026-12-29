"""Choose 2 binary calibration tests and deploy a method on new inputs."""
from itertools import combinations
import numpy as np
from field_belief import compile_graph


def pilot(z):
    m=z.shape[-1]
    a,b=np.array(list(combinations(range(m),2))).T
    # One bit per pair, ties favor earlier library method.
    x=(z[:,0,a]<z[:,0,b]).astype(int)
    return x,z[:,1:].mean(1),a,b


def observe(z,goal):
    # The same menu for both goals. Thresholds and payment scale are fixed.
    thresholds=np.arange(10,100,10)
    x=(z[:,0,:,None]>=thresholds).reshape(len(z),-1).astype(int)
    future=z[:,1:].mean(1)
    if goal=="deploy":
        y=future
    elif goal=="predict":
        # Estimate the expected score of a uniform rollout of the library.
        y=100-((future.mean(1)[:,None]-np.arange(0,101,5))/10)**2
    else:
        raise ValueError(goal)
    return x,y


def fit(z,goal):
    """Build every legal two-step decision tree on the same practice jobs."""
    x,y=observe(z,goal)
    n,k=x.shape
    # Non-negative weighted totals, retaining the common denominator n.
    t=np.stack([1-x,x],2).reshape(n,-1)
    mass=t.T@y/n
    q=(t.T@(t[:,:,None]*y[:,None,:]).reshape(n,-1)/n).reshape(k,2,k,2,-1)
    # Unseen leaves default to the best observed parent, then global.
    root=int(y.mean(0).argmax())
    once=np.where(mass.max(1)>0,mass.argmax(1),root).reshape(k,2)
    leaf=np.where(q.max(-1)>0,q.argmax(-1),once[:,:,None,None])
    value=q.max(-1).sum(3)
    ids=np.arange(k)
    value[ids,:,ids]=-np.inf
    seconds=value.argmax(2)
    first=value.max(2).sum(1).argmax()
    fixed=value.sum(1)
    i,j=np.unravel_index(fixed.argmax(),fixed.shape)
    gains=mass.max(-1).reshape(k,2).sum(1)
    greedy=gains.argmax()
    def rule(initial,response):
        return (int(initial),np.array(response,int))
    policies={"plan":rule(first,seconds[first]),"fixed":rule(i,[j,j]),
              "myopic":rule(greedy,seconds[greedy]),"one":rule(greedy,[greedy]*2),
              "zero":rule(0,[0]*2)}
    # General local summaries. Only one measurement forward.
    def features(w):
        w=w/(w.sum()+1e-20)
        u=w@y
        center=(y-u)
        scale=np.sqrt(w@(center**2).mean(1))+1e-6
        prob=np.clip(w@x,0.,1.)
        hi=(w[:,None]*x).T@y
        lo=u-hi
        delta=(np.maximum(0,hi.max(1)+lo.max(1)-u.max()))/scale
        balance=4*prob*(1-prob)
        # Payoff spread across final actions and correlation of test outcomes.
        effect=(hi-prob[:,None]*u)/scale
        gain_hi=(hi.max(1)-hi[:,u.argmax()])/scale
        gain_lo=(lo.max(1)-lo[:,u.argmax()])/scale
        cross=(w[:,None]*x).T@x-np.outer(prob,prob)
        return np.stack([delta,balance,gain_hi,gain_lo,np.minimum(gain_hi,gain_lo),
                         np.abs(cross).mean(1),np.abs(cross).max(1),
                         np.ptp(effect,axis=1),np.abs(effect).mean(1),
                         (hi.argmax(1)!=lo.argmax(1)).astype(float),np.ones(k)])
    F=np.stack([features(np.ones(n))]+[features(v) for v in t.T])
    return dict(goal=goal,leaf=leaf,once=once,root=root,policies=policies,F=F,
                fitted=[float(u) for u in (y.mean(0).max(),gains.max(),fixed.max(),
                                           value[greedy].max(1).sum(),value.max(2).sum(1).max())])


def program(graph,F,blind=False):
    s=compile_graph(graph)(F)
    i=int(s[0].argmax())
    lines=s[[0,0] if blind else [1+2*i,2+2*i]].copy()
    lines[:,i]=-np.inf
    return i,lines.argmax(1)


def score(model,z,policy,mode="two",cross=False):
    x,y=observe(z,model["goal"])
    i,response=policy
    b=x[:,i]
    # Only the second test selector receives the counterfactual reply.
    j=response[1-b if cross else b]
    c=x[np.arange(len(x)),j]
    pick=model["leaf"][i,b,j,c]
    if mode=="one":pick=model["once"][i,b]
    if mode=="zero":pick=np.full(len(x),model["root"])
    return y[np.arange(len(x)),pick],j,pick
