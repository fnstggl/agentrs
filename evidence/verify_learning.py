"""Independent NumPy check of the PCG64 resampling and raw history means."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
def read(name,n):
    return [json.loads(line) for j in range(n) for line in (root/f'{name}_{j}.jsonl').read_text().splitlines()]
def load(name):
    return json.loads((root/f'{name}.json').read_text())
def check(d,out,seed):
    d=np.array(d)
    ix=np.random.default_rng(seed).integers(len(d),size=(10000,len(d)))
    lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5])
    target=[np.mean(d),lo,hi,np.mean(np.sort(d)[:-1])]
    np.testing.assert_allclose(target,[out[k] for k in ['mean','lo','hi','omit']],atol=1e-12,rtol=0)
    assert (lo>0 and target[-1]>0)==out['pass']
def uncertain():
    H=read("uncertain",4)
    S=load("uncertain_results")
    assert [x['i'] for x in H]==list(range(96800,96896))
    for k in ['original','refined','repeat','blank']:
        def points(name):
            return np.array([[t[name]['rows'] for t in h['tests']] for h in H])
        x=points(k)
        np.testing.assert_allclose(x.mean((0,1)),S['summary'][k]['loss'],atol=1e-12,rtol=0)
        for j in range(3):
            check((x-points('refined'))[:,:,j].mean(1),S['summary'][k]['gains'][j],97761)
def twins():
    from audit_transfer_twins import validate
    H=read("transfer_twins",12)
    validate(H)
    S=load("transfer_twins_results")
    for k in ['common','sixteen','eight','locked']:
        for a in ['info','random','cross','batch','variance','blank']:
            x=np.array([[t['results'][a][k] for t in h['out']] for h in H])
            np.testing.assert_allclose(x.mean(),S[k][a]['loss'],atol=1e-12,rtol=0)
            check([np.mean([t['results'][a][k]-t['results']['info'][k] for t in h['out']]) for h in H],S[k][a]['gain'],70813)
    for k in ['wrong','crossed','restart']:
        check([np.mean([t[k]-t['results']['info']['common'] for t in h['out']]) for h in H],S[k]['gain'],70813)
    checks=[json.loads(line) for line in (root/'transfer_twins_check.jsonl').read_text().splitlines()]
    for k,v in S['exploratory'].items():
        if k=='sameTrees': continue
        a,b=k.split(' minus ')
        check([np.mean([t[a]-t[b] for t in h['out']]) for h in checks],v['gain'],70813)
if __name__=='__main__':
    twins()
    uncertain()
    print("Paired intervals and absolute errors reproduced.")
