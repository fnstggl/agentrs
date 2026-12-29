"""Value an observation by how much it should improve future answers.
Only the possible query inputs are visible. Never score a known label to choose.
"""
import json,sys,time
import numpy as np
from pathlib import Path
from binding import Agent, N, CLASSES, NOISE, fit, FORWARD, REVERSE
from binding_run import generate, PANEL
from study import scores

def joint(s,a,t):
    """P(reply to a, reply to t | history), shape [len(a),len(t),4,4].
    Integrate the latent fresh table once, including when two rows share a cell.
    """
    i,j=s.cells[a],s.cells[t]
    lam=1-NOISE
    x,y=s.post[s.id,i],s.post[s.id,j]
    g=(x*lam+NOISE/CLASSES)*s.base[:,None]
    h=y*lam+NOISE/CLASSES
    def outer(u,v):
        return (u.transpose(0,2,1).reshape(len(a)*CLASSES,-1)@
                v.transpose(0,2,1).reshape(len(t)*CLASSES,-1).T).reshape(len(a),CLASSES,len(t),CLASSES).transpose(0,2,1,3)
    p=outer(g,h)
    # The labels of two probes at one fresh table address are correlated.
    cov=x[:,:,:,None]*(np.eye(CLASSES)-x[:,:,None,:])
    shared=(i[:,None,:]==j[None,:,:])*s.base
    p+=lam**2*(shared@cov.reshape(len(a),N,-1)).reshape(p.shape)
    if s.has:
        left=(s.lookup[i]*s.pr[...,None]).reshape(len(a),-1,CLASSES)
        p+=outer(left,s.lookup[j].reshape(len(t),-1,CLASSES))
    return p

def ask(s,a,t,method):
    if method=='random': return int(a[0])
    if method=='input': return s.ask(a)
    if method=='answer':
        p=joint(s,a,t)
        v=(p*np.log(p/(p.sum(2,keepdims=True)*p.sum(3,keepdims=True)))).sum((2,3)).mean(1)
    elif method=='entropy':
        p=s.forecast(a)
        v=-(p*np.log(p)).sum(-1)
    else: raise ValueError(method)
    return int(a[v.argmax()])

def rollout(x,y,table,method,schedule=None):
    s=Agent(x,table)
    target=np.arange(PANEL,len(x))
    events=[]; forecasts=[]
    for i in range(9):
        forecasts.append(s.forecast(target))
        if i==8: break
        a=np.array([j for j in range(PANEL) if j not in s.used])
        k=ask(s,a,target,method) if schedule is None else schedule[i]
        events.append(k)
        s.see(k,int(y[k]))
    return forecasts,events

def run(seed,n=24):
    start=time.process_time()
    (x,y),test,shift,_=generate(seed,n)
    table,_=fit(x,y,seed+123)
    res=dict(seed=seed,n=n,cpu_fit=time.process_time()-start,sets={})
    for d,(X,Y,I) in [('transfer',test),('replaced',shift)]:
        out=res['sets'][d]={}
        for mode in ('random','input','entropy','answer','wrong','no_transfer'):
            t0=time.process_time()
            rows=[]
            for i,(u,v) in enumerate(zip(X,Y)):
                model=None if mode=='no_transfer' else table
                method='answer' if mode in ('no_transfer','wrong') else mode
                # Cut the path from actual replies to later action choices only.
                # Drive the planner with unrelated replies. Retain real fitting labels.
                schedule=None
                if mode=='wrong':
                    _,schedule=rollout(u,Y[(i+1)%n,:PANEL],model,method)
                pred,events=rollout(u,v[:PANEL],model,method,schedule)
                rows.append([scores(p,v[PANEL:]) for p in pred])
            l,acc=np.mean(rows,0).T
            out[mode]=dict(nll=l.round(7).tolist(),accuracy=acc.round(7).tolist(),cpu=time.process_time()-t0)
        print(d,{k:round(v['nll'][-1],4) for k,v in out.items()},flush=True)
    res['cpu']=time.process_time()-start
    return res

if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(run(int(sys.argv[1])))+'\n')
