"""Diagnostic of the semantics of the forecasts, after inquiry_check replay."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
try:
    from .inquiry_check import a,ARMS,raw,check,evidence,digest
except ImportError:
    from inquiry_check import a,ARMS,raw,check,evidence,digest


def diagnostic(folder,models,receipt):
    results={}
    with np.load(models/'credit/practice.npz',allow_pickle=False) as pack:
        v=pack['v']
        d=json.loads((folder/'credit-practice.json').read_text())
        check(d['hashes']['v']==raw(v.tobytes()) and d['weights']==receipt['weights']['writer'],
              'practice covariates')
    for arm in ARMS:
        rows=a.read(folder,'tapes',arm)
        check(digest([r['data']['events'] for r in rows])==receipt['per_arm'][arm]['events_hash'],
              'replay receipt')
        total=Counter()
        for row in rows:
            data=row['data']
            events=data['events']
            x,y=data['x'],data['y']
            check(digest([x,y])==data['hash'],'paid hash')
            for n in range(6,32):
                ev=events[n]
                check(ev['prefix']==digest([x[:n],y[:n],x[n]]),'prefix')
                before=sum(events[n-1]['mass'])
                after=sum(ev['mass'])
                # Unnormalised signed weights multiply by 15 for matching
                # the newly reported bit and by 1 for its complement.
                clean_one=(after-before if y[n] else 15*before-after)
                check(0<=clean_one<=14*before,'probability')
                clean=clean_one/(14*before)
                report=(clean_one+before)/(16*before)
                if n<16:
                    group='early'
                    obs=[(a.signature(w),z) for w,z in zip(x[:n],y[:n],strict=True)]
                    used=evidence(obs,ev['mode'],ev['sign'])
                    total['copy_occurrences']+=sum(len(s)-4 for s,z in obs)
                    total['with_influence']+=len(used)
                    if arm=='split':
                        check(ev['conditional']==clean,'exact disagreement')
                        stated=(1+14*ev['conditional'])/16
                    else:
                        stated=ev['conditional']
                else:
                    group='late'
                    stated=(1+14*ev['p'])/16
                check(.0625<=stated<=.9375,'noise floor')
                total[group+'_n']+=1
                total[group+'_forecast']+=(stated-y[n])**2
                total[group+'_posterior']+=(report-y[n])**2
                total[group+'_distance']+=abs(report-stated)
        for group in ('early','late'):
            for metric in ('forecast','posterior','distance'):
                k=group+'_'+metric
                total[k]=round(total[k]/total[group+'_n'],9)
        results[arm]=dict(total)
    return results


if __name__=='__main__':
    receipt=json.loads(Path(sys.argv[2]).read_text())
    print(json.dumps(diagnostic(a.ROOT,Path(sys.argv[1]),receipt),sort_keys=True,indent=2))
