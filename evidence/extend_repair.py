"""Extension to 32 rows. Only the evaluator has access to query outcomes."""
from repair_fresh import *
from audit_fresh import read,check

def run(i,h,p):
    start=time.process_time()
    bank,axis=load(CACHE,START_R,i)
    _,targets,_=worlds(START_R,i)
    # Preset balanced subsample, one per independent history.
    j=i%4
    x,y=targets[j]
    m=Motifs(torch.tensor(p['full']))
    out={}
    for name,memory in [('repair',m),('flat',Motifs.empty())]:
        locked=h['rows'][j][name]
        policy=F.Explore(axis,carry=True,routing=Repair(memory,True),exporter=Quantiles(),inquire=Ask('product'))
        t=time.process_time()
        env=host(x,y)
        art,tr,stats=r.E.research_episode(bank,env,24,None,policy=policy)
        ids=[a['row'] for a in tr]
        assert len(set(ids))==len(ids)==24 and ids[:4]==locked['ids']
        assert [[a['forecast'],a['alternative'],a['error']] for a in tr[:4]]==locked['trace']
        assert stats['fits']==132096*7+25*4000
        assert torch.equal(env.y[8:],y[8+torch.tensor(ids)])
        sec=time.process_time()-t
        def grade(a,rows,labels):
            fresh=A.Host(rows.clone(),labels.clone(),x[:0],None)
            return float((r.E.deploy(a,fresh,None,None,x[56:])-y[56:]).square().mean())
        path=[q['before'] for q in tr]+[art]
        losses=[grade(a,env.X[:8+k],env.y[:8+k]) for k,a in enumerate(path)]
        assert losses[:5]==locked['loss']
        # Refit the twelve-row collection on all later data, no graph edits.
        held=grade(path[4],env.X,env.y)
        def fresh_fit(X,Y):
            cold=A.Host(X.clone(),Y.clone(),env.offers.clone(),None)
            obj,tape,work=r.E.research_episode(bank,cold,0,None,policy=replace(policy,carry=False))
            assert not tape and work['fits']==136096
            return grade(obj,X,Y)
        # Same fresh search budget and same number of rows. Include the
        # unbought inputs without answers in the same visible offer pool.
        idx=torch.arange(32)%12
        restart=fresh_fit(env.X,env.y)
        repeated=fresh_fit(env.X[idx],env.y[idx])
        once=fresh_fit(env.X[:12],env.y[:12])
        out[name]=dict(ids=ids,curve=losses,held=held,restart=restart,repeated=repeated,once=once,
                       trace=[[q['forecast'],q['alternative'],q['error']] for q in tr],
                       final=[a.tree for a in art.programs],fits=stats['fits'],cpu=sec)
    return dict(i=i,j=j,arms=out,cpu=time.process_time()-start)


if __name__=='__main__':
    base=Path(__file__).parent
    d=read(sorted(base.glob('fresh_?.jsonl')))
    p=read([base/'repair_practice.jsonl'])
    check(d,p,read([base/'repair_banks.jsonl']))
    for i in map(int,sys.argv[1:]):
        print(json.dumps(run(i,d[i],p[i]),allow_nan=False),flush=True)
