import json,subprocess,sys
from pathlib import Path
from time import process_time,perf_counter
from project import inputs,project
from acquire import *
from emit import emit

def execute(terms,words):
    bodies=[emit(t) for t in terms]
    return fresh(bodies,words)

def fresh(bodies,words):
    data,= [json.loads(subprocess.check_output([sys.executable,'-IB','../deliberation/fresh.py'],
        input=json.dumps([bodies,words]),text=True))]
    return np.array(data)[:,:,-1]

def inspect_case(i,kind,prior):
    start=perf_counter()
    a=project(i,kind)
    init,more,test=inputs(i)
    first=[(x,a(x)) for x in init]
    w,v,blind=(np.array(prior[k]) for k in ['w','v','blind'])
    result=dict(seed=i,kind=kind,first=first,control={},extra=[],arms={})
    for rule in ('learn','disagree','coverage','blind','random','cut'):
        t=process_time()
        s=Session(first,w,i)
        if rule=='learn':
            result['start']=s.terms
            result['prefix']=s.bank
        else:assert s.bank==result['prefix']
        trace=[]
        # A frozen blind planner receives only the first eight observations.
        if rule=='blind':
            rb=np.random.default_rng([389,i])
            pre=[]
            for _ in range(8):
                xs=proposals(s.b,rb)
                z=np.array(xs)
                scores=np.column_stack((np.ones(len(z)),(z>0).mean(1),z.sum(1)/180))@blind-.002
                pre.append((xs,scores))
        for step in range(8):
            if rule=='blind':
                xs,scores=pre[step]
                j=int(scores.argmax()) if scores.max()>0 else 0
                trace.append(dict(x=xs[j],index=j,paid=bool(scores.max()>0),values=scores.tolist()))
                y=a(xs[j])
                trace[-1]['result']=y
                s.refresh(s.tape+[(xs[j],y)])
            else:trace.append(s.buy(a,v,rule))
        if rule=='learn':
            live=s
            result['live_trace']=trace
        result['control'][rule]=dict(terms=s.terms,book=s.book(),cpu=process_time()-t,
               actions=[[e['x'],e['result'],e['paid']] for e in trace])
    tape=live.tape
    arms=result['arms']
    def cold(name,tape,n,prior=w):
        t=process_time()
        s=Session(tape,prior,i,n)
        arms[name]=dict(terms=s.terms,cpu=process_time()-t,book=s.book(),alternatives=len(s.bank))
    arms['serial']=dict(terms=[1023])
    arms['start']=dict(terms=result['start'])
    arms['sparse']=dict(terms=live.b.sparse())
    arms['forced']=dict(terms=paths(live.b.lo))
    for name,t in [('cold16',tape),('reverse',tape[:1]+tape[:0:-1])]:
        cold(name,t,88)
    cold('scratch',tape,88,np.zeros_like(w))
    cold('extended',tape,176)
    replay=Session(first,w,i)
    for x,y in first:
        replay.refresh(replay.tape+[(x,y)])
    arms['replay']=dict(terms=replay.terms,book=replay.book())
    # Identity replay must reproduce offers, forecasts, replacements and work.
    clone=Session(first,w,i)
    for item in result['live_trace']:
        def reproduce(x):
            assert x==item['x']
            return item['result']
        assert clone.buy(reproduce,v,'learn')==item
    assert live.book()==clone.book() and live.terms==clone.terms
    # Keep the late refit independent of regeneration.
    frozen=emit(live.terms)
    result['extra']=[(x,a(x)) for x in more]
    full=tape+result['extra']
    cold('cold32',full,88)
    cold('extended32',full,176)
    late=Session(tape,w,i,88)
    late.refresh(full,88)
    arms['batch_late']=dict(terms=late.terms,book=late.book())
    # Counterfactual effects from exactly the same state, no later labels for replay.
    from copy import deepcopy
    for arm,update in [('live_late',full),('again',tape+tape)]:
        q=deepcopy(live)
        q.refresh(update,88)
        arms[arm]=dict(terms=q.terms,book=q.book())
    assert emit(live.terms)==frozen
    variants=dict(result['control'],**arms)
    programs={k:emit(z['terms']) for k,z in variants.items()}
    programs.update({k:emit(live.terms,k) for k in ['cut','sham','restore'] if k!='cut'})
    programs['path_cut']=emit(live.terms,'cut')
    assert programs['restore']==frozen
    # Grade only after the decisions. Programs with identical bytes may share
    # a fresh interpreter call. Every score uses the actual interpreter output.
    bank=list(dict.fromkeys(programs.values()))
    words=[x for x,y in full]+test
    outputs=fresh(bank,words)
    result['programs']=len(bank)
    gold=np.array([a(x) for x in words])
    grades=result['grades']={}
    for name,body in programs.items():
        pred=outputs[bank.index(body)]
        if name in variants:
            assert np.array_equal(pred,value(variants[name]['terms'],words))
        scores=[]
        for n in [16,32]:
            # Offset fit only. All readers have the same zero-duration measurement.
            offset=int(gold[0]-pred[0])
            scores.append(int(np.sum(pred[32:]+offset==gold[32:])))
        grades[name]=scores+[int(np.sum(pred[:16]+offset==gold[:16])),int(np.sum(pred[:32]+offset==gold[:32]))]
    assert grades['learn']==grades['restore']==grades['sham']
    result['equality']=dict(sixteen=bool(live.b.lo==live.b.hi),free=int(live.b.free.sum()))
    # Measured pair diagnostics are grading-only. No path labels provided to search.
    mask=[a(x.tolist())-a([0]*10)==2 for x in M[PAIR]]
    true=sum(int(t) for t in BIT[mask])
    assert true&~live.b.hi==live.b.lo&~true==0
    assert np.array_equal(value(paths(true),words)+gold[0],gold)
    result['posthoc']=dict(pair_graph=true,exact=true in live.bank,selected=live.terms==paths(true),
                        forced=int(live.b.lo),upper=int(live.b.hi),bank=live.bank,
                        winner_limit=max([int(np.sum(value(paths(g),test)+gold[0]==gold[32:])) for g in live.bank] or [0]))
    result['wall']=perf_counter()-start
    return result

if __name__=='__main__':
    prior=json.loads(Path('prior.json').read_text())
    for i in range(8051,8059):
        for kind in ['relay','fork','serial','offset']:
            row=inspect_case(i,kind,prior)
            print(json.dumps(row,separators=(',',':')),flush=True)
