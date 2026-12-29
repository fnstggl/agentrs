"""Where did the right structure disappear, and does screening repair help?"""
from audit_motif import *
from motif_judge import judge


def summarize(main,truth,attr,repair):
    assert len(main)==len(truth)==len(attr)==len(repair)==16
    ix=np.random.default_rng(815).integers(16,size=(5000,16))
    def ci(d):
        z=d.reshape(16,-1).mean(1)
        return [float(z.mean()),*np.quantile(z[ix].mean(1),[.025,.975]).tolist()]
    hit=[]
    for i,(m,t,a,r) in enumerate(zip(main,truth,attr,repair)):
        assert m['i']==a['i']==r['i']==t['i']==i and len(r['rows'])==len(t['rows'])==len(a['rows'])==4
        for prev,ref,diag,row,(tree,x,y,z) in zip(m['rows'],t['rows'],a['rows'],r['rows'],judge(i)):
            base=prev['live']
            assert diag['loss']==ref['live']==base['loss'][-1]
            assert diag['hits']==base['final'].count(tree)==ref['hits']['live']
            assert row['deep']['ids']==row['trim']['ids']==base['ids']
            assert row['active']['loss'][0]==row['trim']['loss'][0]
            assert set(row)=={'active','trim','deep'}
            hit.append({'live':diag['hits'],**{k:v['final'].count(tree) for k,v in row.items()}})
            for v in row.values():
                assert len(v['loss'])==5 and np.isfinite(v['loss']).all() and min(v['loss'])>=0
                assert len(v['ids'])==len(set(v['ids']))==len(v['trace'])==4 and v['fits']==284192
                assert len(v['final'])==8 and all(sorted(leaves(p))==list(range(5)) for p in v['final'])
                for j,(pred,alt,err) in zip(v['ids'],v['trace']):
                    assert 0<=j<48 and abs(pred-err-float(y[8+j]))<2.e-6
    all_rows=[r for h in attr for r in h['rows']]
    out=dict(early=sum(r['in_beam'][0] for r in all_rows),late=sum(r['in_beam'][-1] for r in all_rows),
             kept=sum(r['rank'][1]>32 and r['in_beam'][-1] for r in all_rows),
             cpu=dict(judge=sum(h['cpu'] for h in truth),attrition=sum(h['cpu'] for h in attr),repair=sum(h['cpu'] for h in repair)))
    a=np.array([[r['live']['loss'] for r in h['rows']] for h in main])
    arrays={'live':a}
    for k in ('deep','trim','active'):
        arrays[k]=np.array([[r[k]['loss'] for r in h['rows']] for h in repair])
    for k,z in arrays.items():
        exact=np.array([r[k]>0 for r in hit]).reshape(16,4)
        out[k]=dict(avg=float(z.mean()),curve=z.mean((0,1)).tolist(),
                    exact=int(exact.sum()),missing_above=int(((z[:,:,-1]>.1)&~exact).sum()),
                    above=int((z[:,:,-1]>.1).sum()),gain=ci(a-z),aligned=ci((a-z)[:,:2]),
                    terminal=ci((a-z)[:,:,-1]))
    out['trim_minus_deep']=ci(arrays['trim']-arrays['deep'])
    out['active_minus_trim']=ci(arrays['active']-arrays['trim'])
    return out


if __name__=='__main__':
    base=Path(__file__).parent
    main=read(sorted(base.glob('motif_?.jsonl')))
    verify(main,read([base/'motif_practice.jsonl']),read([base/'motif_banks.jsonl']))
    print(json.dumps(summarize(main,read([base/'motif_truth.jsonl']),read([base/'motif_attrition.jsonl']),
                              read(sys.argv[1:])),indent=1,allow_nan=False))
