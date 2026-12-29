"""Separate arithmetic path, including the 1,280 revealed outcomes and host-only graph labels."""
from pathlib import Path
from statistics import mean
import copy
import json
import time
from motif_judge import judge
from audit_credit import records,audit

BASE=Path(__file__).parent
ARMS=('original','heavy','learned','same')


def check(data):
    assert len(data)==20
    curves={k:[] for k in ARMS}
    exact={k:[] for k in ARMS}
    mass={k:[] for k in ARMS}
    n=0
    changed=[]
    for i,h in enumerate(data):
        assert h['i']==i and h['seed']==25790000+3000*i
        targets=list(judge(i,25790000))
        assert len(h['rows'])==len(targets)==4
        for row,(tree,x,y,_) in zip(h['rows'],targets):
            for k in ARMS:
                item=row[k]
                assert len(item['ids'])==len(item['trace'])==4
                for j,(f,_,err) in zip(item['ids'],item['trace']):
                    assert abs(f-err-float(y[8+j]))<.000002
                    n+=1
                curves[k].append(item['loss'])
                exact[k].append(tree in item['graphs'])
                mass[k].append(item['graphs'].count(tree)/8)
            changed.append(row['original']['graphs']!=row['same']['graphs'])
    assert n==1280
    return dict(replies=n,changed_with_identical_evidence=sum(changed),arms={
        k:dict(avg=mean(map(mean,v)),last=mean(q[-1] for q in v),
               exact=sum(exact[k]),fraction=mean(mass[k]),
               regressions=sum(q[4]-q[1]>.1 for q in v),
               tail=mean(sorted((q[4] for q in v),reverse=True)[:8]))
        for k,v in curves.items()})


def verify():
    t=time.process_time()
    data=records()
    report=json.loads((BASE/'credit_results.json').read_text())
    out=check(data)
    for k,a in out['arms'].items():
        tr=report['method'][k]
        assert abs(a['avg']-tr['mean'])<1e-10 and abs(a['last']-tr['curve'][-1])<1e-10
        assert a['regressions']==tr['deterioration']
    bad=[]
    for failure in ('unit','duplicate','mismatch','latent','reply','excess','graph','nonfinite'):
        z=copy.deepcopy(data)
        w=z[0]['rows'][0]
        q=w['learned']
        if failure=='unit':
            z[-1]=z[-2]
        elif failure=='duplicate':
            q['ids'][1]=q['ids'][0]
        elif failure=='mismatch':
            w['same']['ids'].reverse()
        elif failure=='latent':
            w['same']['loss'][0]+=.01
        elif failure=='reply':
            q['trace'][3][2]+=1
        elif failure=='excess':
            q['fits']+=1
        elif failure=='graph':
            q['graphs'][0]=[1,2,2]
        else:
            q['loss'][3]=float('nan')
        try:
            audit(z)
            check(z)
        except (AssertionError,ValueError):
            bad.append(failure)
        else:
            raise AssertionError('escaped '+failure)
    return dict(**out,rejected=bad,cpu=time.process_time()-t)


if __name__=='__main__':
    print(json.dumps(verify(),indent=1,allow_nan=False))
