"""Host, counterfactual controls and evaluation only. No target rows in meta-training."""
from pathlib import Path
import json,sys,time
import numpy as np
from binding import Agent, CLASSES, SYMBOLS, CELLS, INPUTS, NOISE, PAIR, MAP, FORWARD, REVERSE, fit
from study import scores

PANEL=48
BUDGET=(0,1,2,4,8,16,32)
def sample(rng,n,allowed,table,rows,x=None):
    if x is None: x=rng.integers(SYMBOLS,size=(n,rows,INPUTS))
    indices=rng.choice(allowed,n)
    pairs=PAIR[indices]
    a,b=(x[np.arange(n),:,k] for k in pairs.T)
    codes=MAP[rng.integers(len(MAP),size=n)]
    s=a*SYMBOLS+b
    truth=table[s] if table.ndim==1 else table[np.arange(n)[:,None],s]
    y=codes[np.arange(n)[:,None],truth]
    return x,np.where(rng.random(y.shape)<NOISE,rng.integers(CLASSES,size=y.shape),y),indices

def generate(seed,n):
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(FORWARD))
    allowed=lambda v: np.r_[FORWARD[v],REVERSE[v]]
    table=rng.integers(CLASSES,size=CELLS)
    x,y,_=sample(rng,128,allowed(order[:18]),table,16)
    evaluation=allowed(order[18:])
    test=sample(rng,n,evaluation,table,PANEL+48)
    changed=sample(rng,n,evaluation,rng.integers(CLASSES,size=(n,CELLS)),PANEL+48,x=test[0])
    return (x,y),test,changed,table

def play(x,y,model,old,plan=False,schedule=None,cut=None):
    # Release only one of the 48 possible replies, after asking.
    # No scoring labels here. All arms see identical candidate inputs.
    agent=Agent(x,model,old)
    out=[]; choices=[]; history=[]
    q=np.arange(PANEL,len(x))
    for t in range(33):
        if t==4 and cut:
            agent=Agent(x,model,old)
            if cut=='rebuild':
                for i,v in history: agent.see(i,v)
        if t in BUDGET:
            d=agent.direction()
            out.append((agent.forecast(q),d[FORWARD]+d[REVERSE],agent.old))
        if t==32: break
        if schedule is not None: idx=schedule[t]
        elif plan and t<8: idx=agent.ask(np.array([i for i in range(PANEL) if i not in agent.used]))
        else: idx=next(i for i in range(PANEL) if i not in agent.used)
        choices.append(idx)
        reply=int(y[idx])
        history.append((idx,reply));agent.see(idx,reply)
    return out,choices

def run(seed,n):
    start=time.process_time()
    (x,y),test,shift,oracle=generate(seed,n)
    record=dict(seed=seed,n=n,training={},sets={})
    models={}
    for m in (4,16,64,128,'shuffled'):
        t0=time.process_time()
        a,b=(x[:m],y[:m]) if isinstance(m,int) else (x,np.random.default_rng(seed+400).permuted(y,axis=1))
        models[str(m)],evidence=fit(a,b,seed+123)
        record['training'][str(m)]=dict(cpu=time.process_time()-t0,likelihood=evidence)
    record['cpu_fit']=time.process_time()-start
    for domain,(X,Y,I) in [('transfer',test),('replaced',shift)]:
        z=record['sets'][domain]={}
        arms={'fresh':(None,0),**{k:(m,.65) for k,m in models.items()},
              'forced':(models['128'],1.),'true_old':(np.eye(CLASSES)[oracle],.65),
              'active':(models['128'],.65),'yoked':(models['128'],.65),
              'fresh_active':(None,0),'erase':(models['128'],.65),'rebuild':(models['128'],.65)}
        # Independent target on identical input menu for feedback-blind action control.
        rr=np.random.default_rng(seed+813)
        # The host supplies a paired schedule without revealing evaluation pair labels.
        # Use another independent target on the same ordered menu.
        r=np.random.default_rng(seed); o=r.permutation(len(FORWARD))[18:]
        others=oracle if domain=='transfer' else rr.integers(CLASSES,size=(n,CELLS))
        _,foil,_=sample(rr,n,np.r_[FORWARD[o],REVERSE[o]],others,X.shape[1],x=X)
        for arm,(model,old) in arms.items():
            t0=time.process_time()
            data=[]
            for i in range(n):
                sch=None
                if arm=='yoked': _,sch=play(X[i],foil[i,:PANEL],model,old,True)
                out,actions=play(X[i],Y[i,:PANEL],model,old,arm in ('active','fresh_active'),sch,
                                 arm if arm in ('erase','rebuild') else None)
                idx=np.where((FORWARD==I[i])|(REVERSE==I[i]))[0][0]
                data.append([[*scores(p,Y[i,PANEL:]),float(d[idx]==d.max())/sum(d==d.max()),w] for p,d,w in out])
            a=np.array(data)
            z[arm]={key:value.round(7).tolist() for key,value in zip(('nll','accuracy','located','trust'),a.mean(0).T)}
            z[arm]['cpu']=time.process_time()-t0
        assert z['rebuild']['nll']==z['128']['nll']
        print(domain,{k:round(v['nll'][4],3) for k,v in z.items()},round(time.process_time()-start,2),flush=True)
    record['cpu']=time.process_time()-start
    return record

if __name__=='__main__':
    Path(sys.argv[3]).write_text(json.dumps(run(int(sys.argv[1]),int(sys.argv[2])))+'\n')
