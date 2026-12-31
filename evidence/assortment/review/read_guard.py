"""Check the post-hoc ascending override separately from the original experiment."""
from collections import Counter
import argparse
from pathlib import Path
import json
import sys
import time
import numpy as np
if __package__:
    from . import read_reuse as rr
else:
    import read_reuse as rr
svc=rr.svc
rd=rr.rd
check=rr.check
BASIC=[0,[list(range(8)) for i in range(6)]]


def matches(x,y):
    # Ascending seats all choose the lowest set bit of the final menu.
    lowest=[(int(m)&-int(m)).bit_length()-1 for a,b,m in x]
    selected=np.eye(8,dtype=int)*6
    return [int(np.array_equal(y,selected[(np.asarray(lowest)+delta)%8])) for delta in (0,1)]


def run(root):
    tapes,initial,changed=[rd.read(root/(name+'.json.gz')) for name in ('buy-reuse','reuse','guard')]
    cases=[(g,k) for g in range(svc.FIRST,svc.FIRST+8) for k in rr.KINDS]
    check(all([(r['g'],r['k']) for r in rows]==cases for rows in (tapes,initial,changed)),'roster')
    totals=Counter()
    charges=Counter()
    scores=np.empty((8,5,2,len(rr.ARMS)))
    for t,old,new in zip(tapes,initial,changed,strict=True):
        goals=rr.confirm_tape(t,old)
        check(t['sha']==new['sha'],'paid origin')
        cache={}
        check(set(new['steps'])==set(old['steps'])=={'3','4'},'horizons')
        for j,n in enumerate((3,4)):
            ref=old['steps'][str(n)]['arms']
            record=new['steps'][str(n)]
            agg=record['arms']
            fits=matches(t['x'][:n],t['y'][:n])
            check(fits==record['matches'] and set(agg)==set(ref)==set(rr.ARMS),'coverage')
            bypass=any(fits)
            if bypass:totals[f'{t["k"]}_overrides_{n}']+=1
            rr.record(charges,'check_once',record['check'])
            for i,name in enumerate(rr.ARMS):
                oldrow=ref[name]
                oldgrade=oldrow['result']
                oldraw=svc.represent(oldrow['spec'])
                check(rr.digest(oldraw)==oldgrade['artifact'],'original claim')
                chosen=BASIC if bypass else oldrow['spec']
                raw=svc.represent(chosen)
                row=agg[name]
                grade=row['result']
                computed=svc.score(t,n,chosen,goals,raw,cache)
                expected=svc.price([record['check'],oldrow['cost']])
                check(expected==row['cost'],'full charge')
                rr.record(charges,'original_fit_per_arm',oldrow['cost'])
                rr.record(charges,'guarded_fit_per_arm',row['cost'])
                rr.record(charges,'calibrate',grade['fee'])
                rr.record(charges,'execute',grade['execution'])
                ok=svc.ok(svc.price(t['bills'][:n])) and svc.ok(svc.price([expected,grade['fee']]))
                q=sum(computed['strata'])/1536 if ok else 0.
                check(grade['ok']==ok and grade['q']==q and all(grade[k]==v for k,v in computed.items()),
                      'guard outcome')
                if not bypass:
                    check(all(oldgrade[k]==grade[k] for k in computed),'unchanged')
                    totals['prior_imperfect_retained']+=int(oldgrade['q']<1)
                scores[t['g']-svc.FIRST,rr.KINDS.index(t['k']),j,i]=q
                delta=q-oldgrade['q']
                totals.update(arms=1,changed_program=int(raw!=oldraw),
                              changed_prediction=int(grade['prediction']!=oldgrade['prediction']),
                              better=int(delta>0),worse=int(delta<0),equal=int(delta==0),
                              misses=int(not ok))
            for lhs,rhs in (('deleted','absent'),('restore','intact'),('wrong','misleading')):
                check(agg[lhs]['result']['artifact']==agg[rhs]['result']['artifact'],'equivalent releases')
    return dict(counts=totals,costs=charges,paired=rr.summarize(scores),score_digest=rr.digest(scores))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('assortment'))
    args=p.parse_args()
    start=time.process_time()
    print(json.dumps(run(args.root),sort_keys=True,separators=(',',':')))
    print('CPU seconds',time.process_time()-start,file=sys.stderr)
