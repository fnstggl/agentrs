"""Test actual stop/continue choices first, then separately pay for missing outcomes."""
from repair_fresh import *
from allocate_train import BASE
from swm2.v3gpu.allocate import Allocator, ranking, heuristics

ORIGIN_ALLOC=21463000


def begin(bank,axis,memory,x,y):
    h=host(x,y)
    policy=F.Explore(axis,carry=True,routing=Repair(memory,True),exporter=Quantiles(),
                     inquire=Ask('product'),pause_after=1)
    flow=r.E.research_episode(bank,h,4,None,policy=policy)
    paid,forecast,stats=next(flow)
    assert len(paid)==1 and len(h.y)==9
    return h,flow,paid[0]+forecast,stats


def finish(h,flow,fund):
    try:
        flow.send(bool(fund))
    except StopIteration as done:
        art,tr,stats=done.value
    else:
        raise RuntimeError("extra decision")
    n=4 if fund else 1
    assert len(h.y)==8+n and len(tr)==n
    assert stats['fits']==(284192 if fund else 140096)
    return art,tr,stats


def grade(pack,h,x,y):
    art,tr,stats=pack
    ids=[q['row'] for q in tr]
    assert len(set(ids))==len(ids) and torch.equal(h.y[8:],y[8+torch.tensor(ids)])
    def score(a,n):
        reset=A.Host(h.X[:n].clone(),h.y[:n].clone(),x[:0],None)
        return float((r.E.deploy(a,reset,None,None,x[56:])-y[56:]).square().mean())
    path=[q['before'] for q in tr]+[art]
    curve=[score(a,8+k) for k,a in enumerate(path)]
    return dict(ids=ids,loss=curve,trace=[[q['forecast'],q['alternative'],q['error']] for q in tr],
                graphs=[[v.tree for v in a.programs] for a in path],fits=stats['fits'])


def group(i,lock,origin=ORIGIN_ALLOC):
    t=time.process_time()
    memory_record=infer(i,origin)
    mem=Motifs(torch.tensor(memory_record['full']))
    bank,axis=load(CACHE,origin,i)
    _,targets,_=worlds(origin,i)
    tie=np.random.default_rng(55783+i).permutation(4)
    policy=Allocator(tuple(lock['weights']))
    t1=time.process_time()
    jobs=[begin(bank,axis,mem,x,y) for x,y in targets]
    view=[a[2] for a in jobs]
    start=time.process_time()
    fund=policy.decide(view,tie)
    decision_cpu=time.process_time()-start
    assert fund.sum()==2
    # All decisions and exports precede any grading or counterfactual.
    deployed=[finish(h,it,f) for (h,it,_,_),f in zip(jobs,fund)]
    t2=time.process_time()
    actual=[grade(pack,h,x,y) for pack,(h,*_), (x,y) in zip(deployed,jobs,targets)]
    t3=time.process_time()
    records=[]
    for j,((x,y),rec) in enumerate(zip(targets,actual)):
        if not fund[j]:
            full=episode(bank,axis,x,y,Repair(mem,True))
            assert rec['ids']==full['ids'][:1] and rec['loss']==full['loss'][:2]
            assert full['trace'][0]+full['trace'][1][:2]==list(view[j])
            rec['extension']=dict(ids=full['ids'],loss=full['loss'],trace=full['trace'],fits=full['fits'])
        records.append(rec)
    return dict(i=i,seed=origin+3000*i,view=view,diagnostic=[a[3] for a in jobs],tie=tie.tolist(),
                score=policy.scores(view).tolist(),fund=fund.tolist(),rows=records,
                cpu=dict(practice_and_setup=t1-t,live=t2-t1,decision_within_live=decision_cpu,
                         grading=t3-t2,counterfactual=time.process_time()-t3))


if __name__=='__main__':
    lock=json.loads((BASE/'allocate_lock.json').read_text())
    for i in map(int,sys.argv[1:]):
        print(json.dumps(group(i,lock),separators=(',',':'),allow_nan=False),flush=True)
