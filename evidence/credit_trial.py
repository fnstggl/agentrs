"""Frozen evidence update from narrower problems. No graded outcomes enter proposals."""
from credit_train import *
from allocate_banks import build

ORIGIN=25790000


def weights():
    return tuple(json.loads((BASE/'credit_weights.json').read_text())['weights'])


def panel_credit(i):
    start=time.process_time()
    bank,axis=load(CACHE,ORIGIN,i)
    tasks,targets,_=worlds(ORIGIN,i)
    mem=Motifs.empty()
    for x,y in tasks:
        mem,fits=mem.observe(bank,x,y)
        assert fits==26880
    w=weights()
    rules=dict(original=None,heavy=credit.EvidenceRule((-2.,)+(0.,)*(len(w)-1)),
               learned=credit.EvidenceRule(w),same=credit.EvidenceRule(w))
    pre=time.process_time()-start
    rows=[]
    for x,y in targets:
        products={}
        for name,rule in rules.items():
            # Counterfactual: the new rule on the original learner's purchased evidence.
            force=tuple(e['row'] for e in products['original'][0][1]) if name=='same' else ()
            p=F.Explore(axis,carry=True,routing=Repair(mem,True),exporter=Quantiles(),
                        inquire=Ask('product'),force=force,evidence_rule=rule)
            h=host(x,y)
            t=time.process_time()
            result=r.E.research_episode(bank,h,4,None,policy=p)
            assert result[2]['fits']==284192 and len(h.y)==12
            products[name]=result,h,time.process_time()-t
        scores={}
        for name,(res,h,cpu) in products.items():
            t=time.process_time()
            score=grade(res,h,x,y)
            frozen=res[1][0]['before']
            blank=A.Host(h.X.clone(),h.y.clone(),x[:0],None)
            hold=float((r.E.deploy(frozen,blank,None,None,x[56:])-y[56:]).square().mean())
            # Record the final trees only. Readout weights are never serialized.
            last=score.pop('graphs')[-1]
            scores[name]=dict(**score,held=hold,graphs=last,cpu=cpu,grade_cpu=time.process_time()-t)
        assert scores['same']['ids']==scores['original']['ids']
        assert scores['same']['loss'][0]==scores['learned']['loss'][0]
        rows.append(scores)
    return dict(i=i,seed=ORIGIN+3000*i,practice_cpu=pre,rows=rows)


if __name__=='__main__':
    if sys.argv[1]=='banks':
        Path(CACHE).mkdir(exist_ok=True)
        fn=lambda i:build(i,Path(CACHE),ORIGIN)
    elif sys.argv[1]=='test':
        fn=panel_credit
    else:
        raise ValueError("banks or test")
    for i in map(int,sys.argv[2:]):
        print(json.dumps(fn(i),separators=(',',':'),allow_nan=False),flush=True)
