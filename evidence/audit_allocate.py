"""Check all choices, funding, realized paths and paired outcomes. Run without -O."""
from allocate_train import BASE, Allocator, ranking, heuristics
from audit_motif import read, leaves, np, json, sys


def recover(data, lock):
    assert len(data)==16 and [h['i'] for h in data]==list(range(16))
    policy=Allocator(tuple(lock['weights']))
    decisions={}
    costs={}
    paths=[]
    for i,h in enumerate(data):
        assert h['seed']==21463000+3000*i and len(h['rows'])==4
        full=[q.get('extension',q) for q in h['rows']]
        view=[q['trace'][0]+q['trace'][1][:2] for q in full]
        assert h['view']==view and np.shape(view)==(4,5)
        d=np.array(h['diagnostic'])
        assert d.shape==(4,5) and np.isfinite(d).all() and d.min()>=0
        tie=np.random.default_rng(55783+i).permutation(4)
        assert h['tie']==list(tie) and np.allclose(h['score'],policy.scores(view),atol=1.e-12)
        decision=policy.decide(view,tie)
        assert h['fund']==list(decision) and decision.sum()==2
        assert sum(q['fits'] for q in h['rows'])==848576
        assert sum(len(q['ids']) for q in h['rows'])==10
        for fund,q,p in zip(decision,h['rows'],full):
            n=4 if fund else 1
            assert ('extension' in q)==(not fund)
            assert p['fits']==284192 and q['fits']==(284192 if fund else 140096)
            assert len(set(p['ids']))==len(p['ids'])==4 and all(type(j) is int and 0<=j<48 for j in p['ids'])
            assert np.shape(p['trace'])==(4,3) and np.isfinite(p['trace']).all()
            assert np.shape(p['loss'])==(5,) and np.isfinite(p['loss']).all() and min(p['loss'])>=0
            assert q['loss']==p['loss'][:n+1] and q['ids']==p['ids'][:n] and q['trace']==p['trace'][:n]
            assert len(q['graphs'])==n+1 and all(len(g)==8 and all(sorted(leaves(z))==list(range(5)) for z in g) for g in q['graphs'])
        paths.append([q['loss'] for q in full])
        choices={**heuristics(view),'learned':policy.scores(view),'variance':d[:,0],
                 'offer_var':d[:,1], 'risk':d[:,4], 'diffuse':-d[:,2], 'misfit':d[:,3]}
        for name,score in choices.items():
            decisions.setdefault(name,[]).append(ranking(score,tie))
        for key,value in h['cpu'].items():
            assert np.isfinite(value) and value>=0
            costs[key]=costs.get(key,0)+value
    return np.asarray(paths),{k:np.asarray(v) for k,v in decisions.items()},costs


def stat(v):
    a=np.asarray(v,dtype=float)
    assert a.ndim==1
    ix=np.random.default_rng(6571).integers(len(a),size=(10000,len(a)))
    lo,hi=np.quantile(a[ix].mean(1),[.025,.975])
    return dict(mean=float(a.mean()),low=float(lo),high=float(hi),wins=int((a>0).sum()),
                omit_best=float(np.sort(a)[:-1].mean()),without_15=float(a[:15].mean()))


def audit(data,lock):
    path,decisions,cpu=recover(data,lock)
    gain=path[:,:,1]-path[:,:,4]
    base=path[:,:,1]
    loss={k:np.where(d,path[:,:,4],base) for k,d in decisions.items()}
    assert np.array_equal(loss['learned'],np.array([[q['loss'][-1] for q in h['rows']] for h in data]))
    loss.update(random=base-.5*gain,even=path[:,:,2:4].mean(2),stop=base,all=path[:,:,4])
    loss['oracle']=base-gain*np.array([ranking(row,np.arange(4)) for row in gain])
    def better(a,b):
        return stat((loss[b]-loss[a]).mean(1))
    tests={k:better('learned',k) for k in ('random',lock['fixed'])}
    passed=all(t['low']>0 and t['omit_best']>0 for t in tests.values())
    return dict(learned_pass=passed,primary=tests,curve=path.mean((0,1)).tolist(),
                terminal={k:float(v.mean()) for k,v in loss.items()},
                over_random={k:better(k,'random') for k in loss if k!='random'},
                learned_over_even=better('learned','even'),
                opportunities=dict(positive=int((gain>0).sum()),over_point_one=int((gain>.1).sum()),
                    worse_point_one=int((gain<-.1).sum()),mean=float(gain.mean()),median=float(np.median(gain))),
                cpu=cpu,queries=dict(paid=16*10,added_counterfactual=16*2*4),
                fits=dict(live=16*848576,added_counterfactual=16*2*284192))


if __name__=='__main__':
    lock=json.loads((BASE/'allocate_lock.json').read_text())
    print(json.dumps(audit(read(sys.argv[1:]),lock),indent=1,allow_nan=False))
