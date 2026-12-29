"""Read all 20 histories without importing learner code. Lower MSE is better."""
from pathlib import Path
import json
import numpy as np
from audit_motif import read,leaves

BASE=Path(__file__).parent
ARMS=('original','heavy','learned','same')


def records():
    return read([BASE/f'credit_panel_{j}.jsonl' for j in range(5)])


def audit(rows):
    banks=read([BASE/'credit_banks.jsonl'])
    assert len(rows)==len(banks)==20
    for i,(h,b) in enumerate(zip(rows,banks)):
        assert h['i']==b['i']==i and h['seed']==b['seed']==25790000+3000*i
        assert len(h['rows'])==4 and 0<h['practice_cpu']<np.inf
        for row in h['rows']:
            assert set(row)==set(ARMS)
            assert row['original']['ids']==row['same']['ids']
            assert row['learned']['loss'][0]==row['same']['loss'][0]
            for k,p in row.items():
                assert len(p['loss'])==5 and min(p['loss'])>=0 and np.isfinite(p['loss']).all()
                assert len(set(p['ids']))==len(p['ids'])==4 and all(type(j) is int and 0<=j<48 for j in p['ids'])
                assert p['fits']==284192 and 0<=p['held']<np.inf
                assert 0<p['cpu']<np.inf and 0<p['grade_cpu']<np.inf
                assert np.shape(p['trace'])==(4,3) and np.isfinite(p['trace']).all()
                assert len(p['graphs'])==8 and all(sorted(leaves(t))==list(range(5)) for t in p['graphs'])
                for j,s in enumerate(p['trace']):
                    for ref in row.values():
                        if p['ids'][:j+1]==ref['ids'][:j+1]:
                            z=ref['trace'][j]
                            assert abs((s[0]-s[2])-(z[0]-z[2]))<2e-5
                if k=='same' and p['ids']==row['learned']['ids']:
                    assert p['loss']==row['learned']['loss'] and p['graphs']==row['learned']['graphs']
    def pull(key,field):
        return np.array([[r[key][field] for r in h['rows']] for h in rows])
    idx=np.random.default_rng(6571).integers(20,size=(10000,20))
    def stat(d):
        a=d.reshape(20,-1).mean(1)
        lo,hi=np.quantile(a[idx].mean(1),[.025,.975])
        return dict(mean=float(a.mean()),low=float(lo),high=float(hi),
                    omit_best=float(np.sort(a)[:-1].mean()),positive=int((a>0).sum()))
    L={k:pull(k,'loss') for k in ARMS}
    def delta(k,t):
        d=L[k]-L[t]
        avg,term=stat(d),stat(d[:,:,-1])
        return dict(all=avg,terminal=term,initial=stat(d[:,:,0]),later=stat(d[:,:,-1]-d[:,:,0]),
                    by_type=[stat(d[:,:2]),stat(d[:,2]),stat(d[:,3])],
                    passed=bool(avg['low']>0 and avg['omit_best']>0 and term['mean']>0))
    gains={k:delta(k,'learned') for k in ['original','heavy','same']}
    table={}
    for k,l in L.items():
        hit=l<=.1
        first=np.where(hit.any(2),hit.argmax(2)+8,13)
        table[k]=dict(mean=float(l.mean()),curve=l.mean((0,1)).tolist(),
                      by_type=[float(l[:,:2].mean()),float(l[:,2].mean()),float(l[:,3].mean())],
                      deterioration=int((l[:,:,4]-l[:,:,1]>.1).sum()),
                      benefit=stat(l[:,:,0]-l[:,:,4]),revision=stat(pull(k,'held')-l[:,:,4]),
                      reached=[int((first==n).sum()) for n in range(8,14)],
                      end_above=int((l[:,:,-1]>.1).sum()),
                      changed=int((pull(k,'ids')!=pull('original','ids')).any(2).sum()),
                      cpu=float(pull(k,'cpu').sum()),grading=float(pull(k,'grade_cpu').sum()))
    assert np.isclose(gains['original']['all']['mean'],
                      gains['same']['all']['mean']+delta('original','same')['all']['mean'])
    fit=json.loads((BASE/'credit_weights.json').read_text())
    return dict(promote=all(gains[k]['passed'] for k in ('original','heavy')),
                choice=gains['same']['all']['low']>0,method=table,gains=gains,
                inference=delta('original','same'),fixed=delta('original','heavy'),
                work=dict(bank_cpu=sum(q['cpu'] for q in banks),practice_cpu=sum(h['practice_cpu'] for h in rows),
                          setup_train=fit['cpu_setup']+fit['cpu_train'],fit_train=fit['fits'],
                          practice=20*8*26880,recipient=20*4*4*284192,additional_fits=20*4*4*6*8,
                          purchases=20*4*4*4))


if __name__=='__main__':
    print(json.dumps(audit(records()),indent=1,allow_nan=False))
