"""Run from this directory with PYTHONPATH=..:../branching and one BLAS thread."""
import numpy as np
import time,json,hashlib
from sklearn.datasets import load_sample_images
from grow import Bank,compile_dag,fit,operands
from grammar import words
from practice import train
from lab.graph import Program
from lab.integer_batch import run
from camera import table
from screen import predict,reference

def digest(obj):
    return hashlib.sha256(obj.encode()).hexdigest()

def choose(bank,ids,y,critic):
    f,_,_=bank.data(ids,y)
    return int(critic.predict(f).argmax())

def buy(bank,get,models,policy):
    critic,active,blind=models
    ids=list(range(8))
    log=[]
    for t in range(8):
        j,h,(opts,b,f,p,loc,ix,value)=bank.plan(ids,get(ids),critic)
        adv=active.predict(f)
        reduced=blind.predict(b)
        score=dict(active=adv,blind=reduced,disagree=p*(1-p),passive=-np.arange(len(p)))[policy]
        a=int(opts[score[opts].argmax()])
        pred=loc[:,a].tolist()
        # Commit action and forecasts before the response.
        record=[j,a,round(float(p[a]),6),pred,round(float(adv[a]),6),
                round(float(reduced[a]),6),int(h[j,bank.s[j,a]]),
                int(opts[reduced[opts].argmax()])]
        answer=int(get([a])[0])
        ids.append(a)
        nxt=choose(bank,ids,get(ids),critic)
        log.append(record+[answer,nxt])
    return ids,log

def programs(bank,ids,y,critic,rng):
    ids=np.array(ids)
    f,p,h=bank.data(ids,y)
    live=int(critic.predict(f).argmax())
    yield 'live',live
    yield 'deprived',choose(bank,ids[:8],y[:8],critic)
    yield 'wrong',choose(bank,ids,np.r_[y[:8],1-y[8:]],critic)
    yield 'replay',choose(bank,np.tile(ids[:8],2),np.tile(y[:8],2),critic)
    yield 'no_growth',0
    yield 'empirical',int(f[:,5].argmin())
    yield 'random',int(rng.integers(len(p)))
    yield 'scrambled',int(rng.permutation(len(p))[live])
    yield 'reverse',choose(bank,ids[::-1],y[::-1],critic)
    # Rao-Blackwellize order-sensitive statistics over alternate orderings.
    scores=[]
    for i in range(8):
        perm=rng.permutation(len(ids))
        scores.append(critic.predict(bank.data(ids[perm],y[perm])[0]))
    yield 'pool',int(np.mean(scores,0).argmax())

def episode(im,site,law,seed,policy,models):
    start=time.process_time()
    x,y,groups,flip=table(im,seed,1)
    if law!='hard':y=(x[:,0]>x[:,1]).astype(int)^int(law=='relabel')
    critic=models[0]
    bank=Bank(x[:72])
    def get(ids):
        assert np.all((np.array(ids)>=0)&(np.array(ids)<72))
        return y[ids].copy()
    ids,log=buy(bank,get,models,policy)
    full=ids+sorted(set(range(72))-set(ids))[:16]
    assert len(set(full))==32
    rng=np.random.default_rng(seed)
    locked=dict(programs(bank,ids,get(ids),critic,rng))
    assert log[0][0]==locked['deprived'] and log[-1][-1]==locked['live']
    assert all(a[-1]==b[0] for a,b in zip(log,log[1:]))
    if policy!='active':locked={'live':locked['live']}
    cold={}
    for n in (16,32):
        # Independently re-induce all fragments and re-evaluate all programs.
        fresh=Bank(x[:72].copy())
        assert fresh.expr==bank.expr and fresh.g==bank.g
        cold[n]=choose(fresh,full[:n],get(full[:n]),critic)
    assert cold[16]==locked['live']
    # Price-sensitive prefix, scored separately from forced budgets.
    stops={}
    if policy=='active':
        for price in (0,.02):
            k=next((i for i,v in enumerate(log) if v[4]<=price),len(log))
            stops[str(price)]=(8+k,log[k][0] if k<8 else locked['live'])
    online=time.process_time()-start
    # No test covariates or labels entered selection.
    a,b=operands(x[72:],bank.g,bank.expr).transpose(1,0,2)
    slots=(a>b).astype(int)
    target=y[72:]
    def grade(j,n,mode='live'):
        tape=full[:n]
        h=fit(bank.s[j:j+1],tape,get(tape))[0]
        graph=compile_dag(bank.g,bank.expr,j,mode=mode)
        vm=Program.load(compile_dag(bank.g,bank.expr,j,h,mode).dump())
        actual=run(vm,words(x[72:]))[:,-1]
        expected=h[(a[j]>0).astype(int)] if mode=='cut' else h[slots[j]]
        assert np.array_equal(expected,actual)
        return int((actual==target).sum()),digest(graph.dump()),digest(vm.dump())
    report={}
    for n in (16,32):
        scores={}
        memory={}
        for key,j in dict(locked,cold=cold[n]).items():
            if j not in memory:memory[j]=grade(j,n)
            scores[key]=memory[j][0]
        j=locked['live']
        if policy=='active':
            scores['cut']=grade(j,n,'cut')[0]
            scores['sham']=grade(j,n,'sham')[0]
            assert scores['sham']==scores['live'] and grade(j,n)==memory[j]
            h=fit(bank.s,full[:n],get(full[:n]))
            possible=np.take_along_axis(h,slots,axis=1)
            scores['best_archive']=int((possible==target).sum(1).max())
            # Ideal fitted head upper bound given the previous two slots.
            old=slots[locked['deprived']]
            scores['old_ceiling']=sum(int(max(np.bincount(target[old==s],minlength=2))) for s in [0,1])
            scores['incumbent_ceiling']=sum(int(max(np.bincount(target[slots[0]==s],minlength=2))) for s in [0,1])
            dup=full+sorted(set(range(72))-set(full))+list(range(72,len(x)))
            for key,v in predict(x[dup],y[dup],n):
                scores[key]=int((v[72:]==target).sum())
            if law=='hard':scores['known']=int((reference(x,groups,flip,1)[72:]==target).sum())
        report[n]=[scores,*memory[j][1:]]
    assert report[16][1]==report[32][1]
    costs={p:[n,grade(j,n)[0]] for p,(n,j) in stops.items()}
    return dict(site=site,law=law,seed=seed,policy=policy,path=log,tape=full,
            groups=bank.g,programs=locked,cold=cold,price=costs,report=report,
            cpu_with_alternatives=round(online,6),cpu_total=round(time.process_time()-start,6))

if __name__=='__main__':
    models=train()
    for site,im in enumerate(load_sample_images().images):
        for seed in range(3100,3116):
            for law in ('hard','keep','relabel'):
                for policy in (['active','blind','disagree','passive'] if law=='hard' else ['active']):
                    print(json.dumps(episode(im,site,law,seed,policy,models),
                                     separators=(',',':')),flush=True)
