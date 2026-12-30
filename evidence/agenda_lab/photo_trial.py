import json,subprocess,sys
from context import *
from photo import examples,process
from incremental import Archive

def fit(tape,w,method,width=28,old=()):
    x,y=zip(*tape)
    bank,carry,stats,cpu=solve(x,y,w,method,width,old=old,seed=192)
    return bank,carry,dict(chosen=bank[0],stats=stats,cpu=cpu,n=len(bank))

def buy(bank,seed,policy):
    # Greedy batch of four splits on hypothetical program predictions.
    # A one-element bank takes the regular schedule with no premium.
    r=np.random.default_rng(seed)
    xs=r.integers(0,256,(128,8),dtype=np.int16)
    xs[64:]=r.choice(np.array([0,1,127,128,254,255],np.int16),(64,8))
    pred=np.array([run(g,xs) for g in bank[:48]],np.int16)
    u,v=np.triu_indices(len(pred),1)
    diff=pred[u]!=pred[v]
    choice=[]
    for j in range(4):
        scores=diff.sum(0)
        if choice:scores[choice]=-1
        sel=int(scores.argmax()) if policy=='active' else j
        if scores[sel]<=0:sel=next(a for a in range(128) if a not in choice)
        choice.append(sel)
        diff[diff[:,sel]]=False
    return dict(words=xs[choice].tolist(),indices=choice,forecast=pred[:,choice].tolist(),
                hypotheses=bank[:48],attempted=int(pred.size))

def session(i,side,w,policy,first):
    start=process_time()
    tape=list(first)
    carry=()
    trace=[]
    for step,width in [(8,6),(12,8),(16,14)]:
        bank,carry,log=fit(tape,w,'learn',width,carry)
        trace.append(log)
        if step==16:break
        key=[8871,i,step]
        offer=buy(bank,key,policy)
        log['offer']=offer
        y=process(i,side,offer['words'])
        log['reply']=y
        tape.extend(zip(offer['words'],y))
    return tape,trace,process_time()-start

def trial(i,side,w):
    x,late,q=examples(i)
    first=list(zip(x,process(i,side,x)))
    assert first==list(zip(x,process(i,1-side,x)))
    paid,trace,t=session(i,side,w,'active',first)
    other,passive,td=session(i,side,w,'default',first)
    arms={'live':trace[-1],'passive':passive[-1]}
    for tag,kind,data in [('pooled','learn',paid),('reverse','learn',paid[:1]+paid[:0:-1]),
                          ('mass','mass',paid),('random','random',paid)]:
        arms[tag]=fit(data,w,kind)[-1]
    replay=first+first
    arms['replay']=fit(replay,w,'learn')[-1]
    fixed=Archive()
    fixed.extend(paid,[])
    candidates=fixed.ranked()
    arms['fixed']=dict(chosen=candidates[0] if candidates else 0,n=len(candidates),cpu=fixed.cpu,work=dict(fixed.work))
    lock=arms['live']['chosen']
    raw=emit(lock)
    full=paid+list(zip(late,process(i,side,late)))
    arms['full']=fit(full,w,'learn')[-1]
    arms['full_mass']=fit(full,w,'mass')[-1]
    arms['initial']=trace[0]
    bodies={k:emit(v['chosen']) for k,v in arms.items()}
    bodies.update({m:emit(lock,m) for m in ['cut','sham','restore']})
    assert bodies['restore']==raw==bodies['live']
    words=[u for u,y in full]+q
    out=np.array(json.loads(subprocess.check_output([sys.executable,'-IB','../deliberation/fresh.py'],
          input=json.dumps([list(bodies.values()),words]),text=True)))[:,:,-1]
    truth=np.array([y for u,y in full]+process(i,side,q))
    scores={}
    for j,k in enumerate(bodies):
        predicted=out[j]
        if k in arms:assert np.array_equal(predicted,run(arms[k]['chosen'],np.array(words,np.int16)))
        scores[k]=[int(np.sum(predicted[32:]+(truth[:n]-predicted[:n])[0]==truth[32:])) for n in (16,32)]
    return dict(i=i,side=side,first=first,extra=full[16:],trace=trace,t=t,default=passive,td=td,
                arms=arms,scores=scores)

if __name__=='__main__':
    w=[np.array(v,'f') for v in json.load(open('binding.json'))['params']]
    for i in range(4050,4056):
        for side in [0,1]:
            print(json.dumps(trial(i,side,w),separators=(',',':')),flush=True)
