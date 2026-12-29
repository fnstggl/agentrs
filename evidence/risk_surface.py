"""Reconstruct the entire risk surface before looking at counterfactual grades."""
from belief_trial import *


def surface(i):
    bank,axis=load(CACHE,ORIGIN,i)
    rows=[]
    t=time.process_time()
    for x,y in new_problems(i):
        hook=Imagine(criterion='conditional')
        def no_outcome(j):
            # Permit recording the selected offer but give no real outcome.
            return torch.tensor(0.)
        h=A.Host(x[:8],y[:8],x[8:56],no_outcome)
        _,trace,_=r.E.research_episode(bank,h,1,None,policy=F.Explore(axis,screen_once=True,inquire=hook))
        forecast=-hook.calls[0]['score']
        assert int(forecast.argmin())==trace[0]['row']
        rows.append(forecast.tolist())
    return dict(i=i,forecast=rows,cpu=time.process_time()-t)


def audit(results):
    assert [d['i'] for d in results]==list(range(16))
    paths=sorted(Path('evidence').glob('belief_?.jsonl'))
    R=[json.loads(s) for f in paths for s in f.read_text().splitlines()]
    assert [d['i'] for d in R]==list(range(16))
    V=[r for d in R for r in d['rows']]
    f=np.array([b['forecast'] for b in results]).reshape(64,48)
    a=np.array([r['outcomes'] for r in V])
    keep=np.arange(64)
    j=f.argmin(1)
    p=np.array([r['selected']['product'] for r in V])
    assert np.array_equal(j,[r['selected']['conditional'] for r in V])
    np.testing.assert_allclose(f[keep,j],[r['forecast'] for r in V],rtol=0,atol=1.e-6)
    def avg(z):
        return paired(z.reshape(16,4).mean(1))
    gaps=a-f
    out=dict(cpu=sum(d['cpu'] for d in results))
    for k,b in [('uniform',np.arange(48)[None,:]),('simulator',j[:,None]),('product',p[:,None])]:
        pair=lambda v:avg(v[keep[:,None],b].mean(1))
        out[k]=dict(predicted=pair(f),actual=pair(a),underestimate=pair(gaps))
    out['extra_gap_at_minimum']=avg(gaps[keep,j]-gaps.mean(1))
    out['advantage_predicted_vs_uniform']=avg(f.mean(1)-f[keep,j])
    out['advantage_actual_vs_uniform']=avg(a.mean(1)-a[keep,j])
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        print(json.dumps(audit([json.loads(s) for f in sys.argv[2:] for s in Path(f).read_text().splitlines()]),indent=1))
    else:
        for i in map(int,sys.argv[1:]):
            print(json.dumps(surface(i),separators=(',',':')),flush=True)
