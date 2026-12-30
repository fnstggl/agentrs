"""Second workflow study. Scripts read only development host calls."""
from pathlib import Path
import json,sys
from collections import Counter
from time import process_time_ns
from .workflow_study import train,restart,KINDS,randoms,deploy,build
from .workflow import session,extend,ROOT,encode,calibrate,recover
from .workflow_verify import device,catalog,_fit,_score,count,_verify_export,_verify_cut,trace
from .workflow_forensics import ambiguity,latent
from .separating import buy
from .run import digest

ARMS=('original','rivals','cut','coverage')
def fork(base,d,p):
    pool=[(ROOT,0.)]
    bill=Counter()
    for i,z in enumerate(d):
        pool=extend(pool,[encode(base,z)],p,bill) if pool else []
        if i>=8 and not pool:pool=recover(base,d[:i+1],p,bill,384,'diverse')
    return pool

def run_arm(base,d,pool,p,seed,mode,ask):
    it=buy(base,d,pool,p,seed,mode)
    e=next(it)
    events=[]
    for i in range(2):
        w=e['word']
        assert len(w)==10
        before=digest(e)
        y=ask(w)
        assert digest(e)==before
        events.append(e)
        try:e=it.send(y)
        except StopIteration as done:
            assert i==1
            return events,done.value
    raise AssertionError

def trial(h,seed,k,p,clean=True):
    book=catalog(h)[int(k=='foreign')]
    b,t,w=device(seed,k,book)
    ask=lambda word:trace(t,word)
    first=[(x,ask(x)) for x in w]
    base=calibrate(b,first)
    old=session(b,first,ask,p,seed)
    d=old['data'][:14]
    pool=fork(base,d,p)
    snap=digest(pool)
    assert snap==old['events'][5]['after']
    late=[(x,ask(x)) for x in randoms(f'wf-late/{seed}',16,12)]
    scores={}
    arms={}
    def score(a,g,rows,ns=(16,32),isolated=False):
        scores[a]={}
        for n in ns:
            stats=count(g,rows[:n],t)
            labels=_fit(g,rows[:n])
            assert _score(g,labels,t)==stats[:2]
            if isolated:_verify_export(deploy(g,rows[:n]),g,labels,[x for x,_ in rows],clean)
            scores[a][str(n)]=stats
    for mode in ARMS:
        events,(g,rows,bill)=run_arm(base,d,pool,p,seed,mode,ask)
        assert snap==digest(pool)==events[0]['before']
        assert len(rows)==16 and rows[:14]==d
        if mode=='original':
            assert rows==old['data'] and events==old['events'][6:] and g==old['graph']
        if mode=='cut' and pool:
            assert events[0]['alternatives']==arms['rivals']['events'][0]['alternatives']
        cold,cb=restart(base,rows,p,'fresh')
        assert cold==g
        batch,bb=restart(base,rows,p,'constraint')
        allrows=rows+late
        score(mode,g,allrows,isolated=mode=='rivals')
        score(mode+'_batch',batch,allrows)
        out=arms[mode]=dict(events=events,extra=rows[14:],graph=g,batch=batch,
                            cost=bill,cold=cb,batch_cost=bb)
        if mode=='rivals':
            tokens,graphs,edge=build(b,g,rows)
            _verify_cut(graphs,edge)
            out.update(tokens=tokens,edge=edge)
            score('edge_cut',graphs['cut'],allrows)
            for alg in ('fresh','constraint'):
                rebuilt,bills=restart(base,allrows,p,alg)
                out[alg+'32']=[rebuilt,bills]
                score(alg+'32',rebuilt,allrows,(32,))
        if k in ('loop','branch','foreign'):
            out['ambiguity']=ambiguity(base,latent(seed,k,book),rows,(t['graph'],t['labels']),k)
    return dict(seed=seed,kind=k,shared=d,snapshot=snap,initial=old['events'][:6],
                original_cost=old['bill'],late=late,arms=arms,scores=scores)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    root,h=Path(sys.argv[1]),int(sys.argv[2])
    priors,info=train(h)
    with (root/f'sep{h}.jsonl').open('x') as f:
        print(json.dumps(info),file=f,flush=True)
        for i in range(8):
            for k in KINDS:
                start=process_time_ns()
                r=trial(h,53000000+100*h+i,k,priors['joint'])
                r['cpu_ns']=process_time_ns()-start
                print(json.dumps(r,separators=(',',':')),file=f,flush=True)
