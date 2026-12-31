"""Recompute a choice from the logged shortlist using only its paid prefix."""
from pathlib import Path
import argparse
from collections import Counter
import json
import math
import numpy as np
if __package__:
    from .read_world import HERE,archive,ols,require,sha,signal
    from .read_tape import verify
    from .read_static import assignment,check_logs,losses
else:
    from read_world import HERE,archive,ols,require,sha,signal
    from read_tape import verify
    from read_static import assignment,check_logs,losses


def decide(x,y,menu,e,stats):
    work=e['work']
    require((work['chains'],work['steps'],work['style'],work['seed'])==(6,1450,0,173424+len(x)))
    winner,ties=check_logs(x,y,work)
    stats['static_ties']+=int(ties>1)
    models=e['models']
    logs=work['logs']
    require(len({sha(r) for r in models})==len(models) and 1<=len(models)<=10)
    paid=np.stack([signal(m,x)[0] for m in models])
    cost=losses(paid,y)[0]
    prior=np.array([-42,-42,0,4])
    recorded=np.array([z[0]+prior[1 if i==0 else (2 if i<=6 else 3)]
                       for i,z in enumerate(logs)])
    for s,u in zip(models,cost):
        if s[0]<2:
            require(assignment(s)==winner,'static')
        stats['models']+=1
    adjusted=cost+prior[[m[0]for m in models]]
    require(np.all(adjusted[1:]-adjusted[:-1]>=-1e-7),'ordering')
    require(abs(min(recorded)-adjusted[0])<1e-7)
    pool=recorded.tolist()
    for value in adjusted:
        j=min(range(len(pool)),key=lambda j:abs(pool[j]-value))
        require(abs(pool.pop(j)-value)<1e-7,'paid loss')
    temperature=max(10.,(max(adjusted)-min(adjusted))/4)
    rel=np.exp(-adjusted/temperature+min(adjusted)/temperature)
    weights=rel/rel.sum()
    require(weights.shape==np.shape(e['logits']))
    delta=float(np.max(np.abs(weights-e['logits'])))
    require(delta<1e-8 and abs(sum(e['logits'])-1)<1e-12,'weights')
    stats['max_weight_error']=max(delta,stats['max_weight_error'])
    fits=np.array([ols(z,y)for z in paid])
    q=np.stack([signal(m,menu)[0]for m in models])
    z=q*fits[:,None,None,0]+fits[:,None,None,1]
    center=np.tensordot(weights,z,axes=(0,0))
    var=np.tensordot(weights,(z-center)**2,axes=(0,0))
    gain=np.log1p(var/.64).sum(axis=1)
    counts=np.bincount(np.asarray(x[2:]).ravel()//1024,minlength=8)
    for p in range(8):
        gain+=2.5*np.log1p(((menu//1024)==p).sum(1)/(3+counts[p]))
    first=int(np.argmax(gain))
    best=e['selection']
    require(0<=best<len(menu) and e['candidates']==sha(menu.tobytes()))
    diff=float(np.max(abs(center[best]-e['forecast'])))
    require(diff<1e-7 and abs(gain[best]-e['expected'])<1e-7)
    require(gain[first]-gain[best]<1e-8,'ranking')
    stats['max_forecast_error']=max(diff,stats['max_forecast_error'])
    stats['close']+=int(((gain[first]-gain)<1e-8).sum()>1)
    stats['first_difference']+=int(first!=best)
    stats['different_nonstatic']+=int(first!=best and len(models)>1)
    stats['max_loss'] = max(stats['max_loss'],float(gain[first]-gain[best]))
    # A second path verifies the floating checksum in the disclosed
    # reduction order. Independent ranking above uses new weights and OLS.
    width=paid.reshape(len(models),-1)
    xbar=width.mean(1)
    yc=np.ravel(y)
    centered=width-xbar[:,None]
    slope=(centered*(yc-yc.mean())).sum(1)/(centered*centered).sum(1)
    fitted=q*slope[:,None,None]+(yc.mean()-slope*xbar)[:,None,None]
    w=np.asarray(e['logits'])
    avg=np.einsum('ijk,i->jk',fitted,w)
    variance=np.einsum('ijk,i->jk',(fitted-avg)**2,w)
    exact=np.log1p(variance/.64).sum(1)
    density=np.eye(8)[menu//1024].sum(axis=1)
    exact+=2.5*(np.log(3+counts+density)-np.log(3+counts)).sum(1)
    require(sha(exact.tobytes())==e['criterion'] and int(exact.argmax())==best,'checksum')
    require(float(exact[best])==e['expected'] and avg[best].tolist()==e['forecast'])
    return menu[best].tolist()


def run(root):
    stats=Counter()
    receipts=[]
    for t in archive(root,'buy-active'):
        verify(t,'active')
        x,y=t['x'],t['y']
        require(t['seed']==917535)
        r=np.random.default_rng(917535)
        require(x[2]==[1023,31]+r.integers(8192,size=4).tolist())
        b=sum(y[0])/6
        initial=[[0.]*6,[0.]*5+[40.],[y[1][-1]]+[b]*5]
        require([z['forecast'] for z in t['events'][:3]]==initial)
        stats['opening']+=3
        for j,e in enumerate(t['events'][3:],3):
            menu=r.integers(8192,size=(256,6))
            require(decide(x[:j],y[:j],menu,e,stats)==x[j])
            stats['selections']+=1
            stats['candidates']+=len(menu)
            receipts.append([t['g'],t['k'],j,t['seals'][j],e['criterion']])
    return dict(stats=stats,digest=sha(receipts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(run(p.parse_args().root),sort_keys=True,indent=2))
