"""Audit the archived panel using only precommitted schedules and paired histories.

The independent cost calculation uses raw losses and the number of purchases.
It does not rely on the learner's exported aggregate metrics.
"""
import itertools
import json
import sys
from statistics import mean
import numpy as np


def audit(files):
    blocks=[json.loads(line) for path in files for line in open(path)]
    assert len(blocks)==12 and [d['idx'] for d in blocks]==list(range(12))
    assert all(b['seed']==1542000+2000*j for j,b in enumerate(blocks))
    prices=[0.,.0001,.001,.003,.01]
    out={}
    seen=set()
    for b in blocks:
        assert len(b['rows'])==15
        for j,r in enumerate(b['rows']):
            assert r['case']==('compose','switch','new')[j//5]
            assert r['seed']==b['seed']+600+(j//5)*50+j%5
            assert r['seed'] not in seen
            seen.add(r['seed'])
            assert len(r['loss'])==len(r['passive'])==9
            assert len(r['ids'])==len(set(r['ids']))==8
            assert all(0<=q<48 for q in r['ids'])
            assert r['loss'][0]==r['passive'][0]
            assert len(r['features'])==8 and all(int(f[0])==i and len(f)==14 for i,f in enumerate(r['features']))
            assert 0<=r['bought']<=8 and r['used']==8800*(1+r['bought'])
            assert r['fits']==8800*9
    for group in ['all','compose','switch','new']:
        rows=[[r for r in b['rows'] if group=='all' or r['case']==group] for b in blocks]
        flat=list(itertools.chain.from_iterable(rows))
        x=np.array([r['bought'] for r in flat])
        losses=np.array([r['loss'] for r in flat])
        live=losses[np.arange(len(x)),x]
        blind=losses[:,2]
        ref=losses[:,0]
        bad=ref>.1
        cured=(live<=.1)&bad
        missed=(x==0)&bad
        changed=[r['revised'] for r in flat]
        price={}
        for p in prices:
            c=losses.mean(0)+p*np.arange(9)
            price[str(p)]={'live':float(live.mean()+p*x.mean()),'best_index':int(c.argmin()),'best_cost':float(c.min())}
        diff=(blind-live+(2-x)*.003).reshape(12,-1).mean(1)
        swap=np.array(list(itertools.product([-1,1],repeat=12)))@diff
        # Descriptive exact sign permutation under the symmetric null.
        out[group]=dict(problems=len(x),used=int(sum(x)),fits=sum(r['used'] for r in flat),
                        over_budget=int((x>2).sum()),stopped=int((x==0).sum()),
                        new_graph=sum(changed),unchanged_and_bought=int(sum(x>0)-sum(changed)),
                        bad=int(bad.sum()),fixed=int(cured.sum()),missed=int(missed.sum()),
                        created=int(sum((live>.1)&~bad)),mse=float(live.mean()),blind_mse=float(blind.mean()),
                        passive_mse=float(mean(r['passive'][2] for r in flat)),
                        per_history=diff.tolist(),wins=int(sum(diff>0)),leave_one_out_low=float((sum(diff)-max(diff))/11),
                        sign_p=float(np.mean(swap>=sum(diff)-1e-10)),price=price)
    return out


if __name__=='__main__':
    print(json.dumps(audit(sys.argv[1:]),indent=2,allow_nan=False))
