"""Check saved paired curves and build a compact independent numerical audit.
Run after the experiments, from the root, on the published evidence files.
"""
import json
from pathlib import Path
from statistics import mean
from collections import Counter
import math

DIR=Path(__file__).resolve().parent


def obj(name):
    return json.loads((DIR/(name+'.json')).read_text())


def rows(name):
    return [json.loads(line) for line in (DIR/(name+'.jsonl')).read_text().splitlines()]


def check():
    initial=rows('signs')
    proof=obj('diagnosis')['blocks']
    fresh=rows('confirm_sign_0')+rows('confirm_sign_1')
    assert len(initial)==len(proof)==len(fresh)==12
    counted=set()
    report={}
    for stage,test,truth,ref,canon in [('dev',initial,815000,obj('signs'),obj('canonical_dev')),
                                       ('fresh',fresh,867000,obj('confirm_sign'),obj('canonical'))]:
        counts=Counter()
        for i,b in enumerate(test):
            assert b['idx']==i and b['seed']==truth+1000*i
            assert len(b['rows'])==(4 if stage=='dev' else 12)
            c=canon[str(b['seed'])]
            assert c['probe']==b['probe'][1]
            if stage=='dev':
                old={r['seed']:r for r in obj(f'mixed_{i}')['rows']}
                assert proof[i]['seed']==b['seed']
                diagnostic={r['seed']:r for r in proof[i]['rows']}
            for r in b['rows']:
                k=r['seed']
                assert k not in counted
                counted.add(k)
                assert all(len(r[a])==5 and all(math.isfinite(z) and z>=0 for z in r[a]) for a in ('base','fixed'))
                if stage=='dev':
                    assert old[k]['curves']['new']==r['base']
                    assert abs(diagnostic[k]['chosen']-r['base'][-1])<=1e-6
                    assert r['truth']==diagnostic[k]['expected']
                else:
                    assert r['restore']==r['fixed'][-1]
                    assert r['base']==r['fixed_by_sign'][0]
                    assert r['locked']==r['fixed_by_sign'][r['initial_sign']][-1]
                    i2=(r['signs'][0]<0)+2*(r['signs'][1]<0)
                    assert r['fixed_by_sign'][i2][-1]==r['fixed'][-1]
                if r['case']=='compose':
                    counts[(b['probe'][1]<0,r['original']==r['truth'],r['graph']==r['truth'])]+=1
        for name in ('compose',) if stage=='dev' else ('compose','old','switch'):
            R=[[r for r in b['rows'] if r['case']==name] for b in test]
            assert all(len(a)==4 for a in R)
            flat=sum(R,[])
            for a in ('fixed','base') if stage=='dev' else ('fixed','base','passive','active','replay'):
                for j in range(5):
                    assert abs(mean(r[a][j] for r in flat)-ref[name]['curves'][a][j])<5.1e-7
            for k in (0,1):
                assert abs(mean(r[('original','graph')[k]]==r['truth'] for r in flat)-ref[name]['exact'][k])<1e-10
            report[stage+' '+name]=dict(
                mse32={k:mean(r[k][-1] for r in flat) for k in ('base','fixed')},
                at05={k:[sum(r[k][j]<=.05 for r in flat) for j in range(5)] for k in ('base','fixed')},
                exact=[sum(r[k]==r['truth'] for r in flat) for k in ('original','graph')],
                histories=[round(mean(r['base'][-1]-r['fixed'][-1] for r in a),6) for a in R])
        report[stage+' counts (negative correlation, baseline correct, repaired correct)']={str(k):v for k,v in counts.items()}
    return report


if __name__=='__main__':
    print(json.dumps(check(),indent=2))
