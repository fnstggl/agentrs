"""Reconstruct matched averages, paired intervals and gate from saved records."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (106220 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return (2 * np.floor(p*(n//2)) + np.arange(n)%2).astype(int)

def audit(a, out):
    n = len(a)
    idx = draws(n)
    means = {}
    rates = {}
    for k in ['ordinary','trim','learned','generic','priorOnly','early','full','fixed']:
        def arm(v):
            return [w['fixed'] for w in v['out']['full']] if k=='fixed' else v['out'][k]
        q = np.array([[r['fits']+[r['common']]+[b['loss'] for b in r['robust']] for r in arm(v)] for v in a])
        assert q.shape == (n,2,8) and np.isfinite(q).all()
        means[k] = q.mean(axis=1)
        np.testing.assert_allclose(q.mean(axis=(0,1)),out['report'][k]['loss'],atol=1e-12,rtol=0)
        rates[k] = (q[:,:,:5]<=.01).sum(axis=(0,1)).tolist()
        assert rates[k][-1]==out['report'][k]['reached']
    verified=0
    passed={}
    for name, data in out['diff'].items():
        if name=='oneLess':
            data=[data]
            pairs=[('trim',4,'full',3)]
        elif name=='fixedEffect':
            pairs=[('ordinary',j,'fixed',j) for j in [4,5]]
        elif name=='refit':
            pairs=[('full',j,'full',j+2) for j in [4,5]]
        else:
            l,r=name.split(' minus ')
            pairs=[(l,j,r,j) for j in range(4,4+len(data))]
        passed[name]=True
        for pos, ((l,j,r,h),ref) in enumerate(zip(pairs,data,strict=True)):
            d=means[l][:,j]-means[r][:,h]
            bounds=np.quantile(d[idx].mean(1), [.025,.975])
            checks=[*bounds, np.delete(d, d.argmax()).mean(), d[::2].mean(), d[1::2].mean(), d.mean()]
            np.testing.assert_allclose(checks,[ref[k] for k in ('lo','hi','omit','arc','corner','mean')],atol=1e-12,rtol=0)
            assert (min(checks)>0)==ref['passed']
            if pos<2:
                passed[name] &= ref['passed']
            verified+=1
    gate=all(passed[k+' minus full'] for k in ('ordinary','trim','learned','priorOnly'))
    assert gate==out['robust']
    assert (gate and passed['generic minus full'] and passed['early minus full'])==out['experience']
    return dict(intervals=verified,within_point01_at_8_through_12=rates, histories=n)

if __name__=='__main__':
    panel=sum((rows('suspect_'+str(j)+'.jsonl') for j in range(40)),[])
    checks=rows('suspect_check.jsonl')
    assert [r['i'] for r in panel]==[v['i'] for v in checks]==list(range(106000,106160))
    assert all(len(k['out'])==7 and k['stress']==(k['i']>=106128) for k in panel)
    results=json.loads((ROOT/'suspect_results.json').read_text())
    print(json.dumps(dict(primary=audit(panel[:128],results['primary']), stress=audit(panel[128:],results['stress']),
                          checks=sum(v['tests'] for v in checks),max_error=max(v['max'] for v in checks),
                          stale_identified=sum(v['hit'] for v in checks)),indent=2))
