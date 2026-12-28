"""Cross-check committed independent-stream results without fitting any model."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

def get(name):
    return json.loads(Path(name+'_evidence.json').read_text())

def check():
    curves=get('curves')
    calibration=get('calibration')
    diagnostics=get('diagnostics')
    for data in (curves['original'],curves['span'],calibration['repeat'],calibration['gate']):
        rows=data['streams']
        assert len(rows)==len({r['seed'] for r in rows})==16
        for r in rows:
            for f,a in r['errors'].items():
                assert set(a)==set(rows[0]['errors'][f])
                for x in a.values():
                    assert len(x)==len(data['budgets']) and np.all(np.isfinite(x)) and min(x)>=0
    for a,b in zip(curves['original']['streams'],curves['mismatch']):
        assert a['seed']==b['seed']
        for fam in ['switch','wave','null']:
            for n in curves['original']['counts']:
                assert abs(a['errors'][fam]['p'+str(n)][3]-b[fam]['base'+str(n)])<1e-8
    for r in calibration['gate']['streams']:
        for f in ['switch','wave']:
            d=r['errors'][f]
            assert abs(d['full8192'][0]-d['freeze8'][0])<1e-8
    for f in ('switch','wave'):
        for arm in ('related','recurring','span'):
            v=calibration['repeat'] if arm!='span' else curves['span']
            ids=[str(k) if arm=='span' else arm+str(k)+'_direct' for k in [128,512,2048,8192]]
            loss=np.array([[r['errors'][f][k][v['budgets'].index(32)] for k in ids] for r in v['streams']])
            wins=(np.diff(loss,axis=1)<0).sum(0)
            sig=max(binomtest(w,16,.5,alternative='greater').pvalue for w in wins)
            print(f,arm,'stepwise wins',wins,'largest one-sided p',sig)
        old=diagnostics['forensics/details']['panel'][f]['2048']
        assert abs(old['mse_32_delta'][0]-old['collector_using_ridge'][0]-old['reader_on_own'][0])<1e-8
        for n in (0,2048):
            cases=[x for x in diagnostics['panel'] if x['family']==f and x['n']==n]
            assert len(cases)==4
            np.testing.assert_allclose(np.mean([x['old'][2] for x in cases]),
                         diagnostics['forensics/details']['panel'][f][str(n)]['mse_32'][0],atol=6e-7)
            print(f,n,'panel old, fixed and (if trained) narrow and broad',
                  np.mean([x['old'][2] for x in cases]),np.mean([x['alternatives'][2] for x in cases],axis=0))

if __name__=='__main__':
    check()
