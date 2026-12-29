"""Paired measurement and history checks for the curved deployment."""
from pathlib import Path
import json
import numpy as np
from audit_lag import lags
root=Path(__file__).resolve().parent
arms=['uniform','sections','plain','trained']
def memory():
    state=json.loads((root/'moment_memory.json').read_text())
    records=state['records']
    assert [r['i'] for r in records]==list(range(102300,102364))
    ok=[r for r in records if r['m'] is not None]
    mat=np.mean([np.outer(r['m'],r['m'])+np.asarray(r['C']) for r in ok],axis=0)
    prior=.12*np.diag(np.square([.125,.16,.12,.07,.04,.022]))+.88*mat
    np.testing.assert_allclose(prior,np.asarray(state['prior']),rtol=0,atol=1e-14)
    assert np.min(np.linalg.eigvalsh(prior))>0
    return len(ok)
def read():
    H=[json.loads(l) for i in range(8) for l in (root/f'moment_trial_{i}.jsonl').read_text().splitlines()]
    assert [h['i'] for h in H]==list(range(103000,103064))
    for h in H:
        assert h['shape']==('wave' if h['i']%2 else 'arc')
        assert list(h['out'])==arms and len(h['lag'])==2
        for k,rows in h['out'].items():
            assert len(rows)==2
            for j,w in enumerate(rows):
                assert set(w)=={'own','fixed'}
                for mode,x in w.items():
                    assert len(x['loss'])==2
                    ids=[t[0] for t in x['trace']]
                    assert len(set(ids))==len(ids)==4 and all(0<=v<24 for v in ids)
                    assert np.isfinite(x['trace']).all()
                    if mode=='fixed':
                        assert [t[::3] for t in x['trace']]==[t[::3] for t in h['out']['uniform'][j]['own']['trace']]
                if j:
                    assert w['own']['trace'][0][:3]==rows[0]['own']['trace'][0][:3]
                if k=='uniform':
                    assert w['own']==w['fixed']
    return H
def audit(H):
    ix=np.random.default_rng(9301).integers(32,size=(10000,2,32))
    ix=np.hstack([ix[:,0]*2,ix[:,1]*2+1])
    def compare(d):
        assert d.shape==(64,) and np.isfinite(d).all()
        lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5])
        omit=np.sort(d)[:-1].mean()
        arc,wave=d[::2].mean(),d[1::2].mean()
        return dict(gap=d.mean(),lo=lo,hi=hi,wins=int(sum(d>0)),harms=int(sum(d<0)),omit=omit,
                    arc=arc,wave=wave,passed=bool(min(lo,arc,wave,omit)>0))
    tests={}
    for mode in ['own','fixed']:
        x={k:np.array([[w[mode]['loss'] for w in h['out'][k]] for h in H]) for k in arms}
        assert all(v.shape==(64,2,2) and (v>=0).all() and np.isfinite(v).all() for v in x.values())
        exact={k:sum(lags(w[mode]['tree'])==h['lag'][j] for h in H for j,w in enumerate(h['out'][k])) for k in arms}
        tests[mode]=dict(mse={k:v.mean((0,1)).tolist() for k,v in x.items()},
            arc={k:v[::2].mean((0,1)).tolist() for k,v in x.items()},
            wave={k:v[1::2].mean((0,1)).tolist() for k,v in x.items()},
            exact=exact,contrasts={a+' minus '+b:[compare(z) for z in (x[a]-x[b]).mean(1).T]
                          for a,b in [('uniform','plain'),('sections','plain'),('plain','trained'),('uniform','trained')]})
    errors={k:np.array([h['errors'][k] for h in H]) for k in arms}
    assert all(v.shape==(64,) and np.isfinite(v).all() and (v>=0).all() for v in errors.values())
    passed=lambda m,c:all(v['passed'] for v in tests[m]['contrasts'][c])
    return dict(tests=tests,direct={k:[v.mean(),v[::2].mean(),v[1::2].mean()] for k,v in errors.items()},
                prior_records=memory(),ms=sum(h['ms'] for h in H),
                nonlinear=passed('own','uniform minus plain') and passed('own','sections minus plain') and passed('fixed','uniform minus plain'),
                experience=all(passed(m,'plain minus trained') for m in tests))
if __name__=='__main__':
    print(json.dumps(audit(read()),indent=2))
