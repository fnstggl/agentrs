"""Regrade post-hoc controls. Censored minimal-machine searches stay unknown."""
from pathlib import Path
import json
from collections import Counter
from lab.graph import check

def load(k):
    rows=list(map(json.loads,(Path(__file__).parent/(k+'.jsonl')).read_text().splitlines()))
    check(len(rows)==80)
    return rows

def report():
    main,ordinary,constrained,unique=[load(k) for k in ('main','ordinary','constrained','unique')]
    out={}
    for arm in ['passive','live','full']:
        stats=Counter()
        alt=[]
        for src,o,c,t in zip(main,ordinary,constrained,unique):
            check(all(r['w']==src['weights'] and r['seed']==src['seed'] for r in (o,c,t)))
            if src['weights']==[1,0,0]:continue
            check(c[arm]['states']==t[arm]['st'] and c[arm]['witness']!='cap')
            stats['greedy_exact']+=o[arm]['witness'] is None
            stats['cold_exact']+=c[arm]['witness'] is None
            stats['cold_cpu']+=c[arm]['cpu']
            stats['greedy_cpu']+=o[arm]['cpu']
            solved=t[arm]['closed']
            censored=t[arm]['censored']
            stats['unambiguous']+=solved
            stats['unknown']+=censored
            stats['ambiguous']+=bool(t[arm]['alt'])
            stats['live_wrong_on_unambiguous']+=solved and not src['arms'][arm]['exact']
            check(solved+censored+bool(t[arm]['alt'])==1)
            if t[arm]['alt']:
                alt.append([t['seed'],t['w'],src['arms'][arm]['exact'],c[arm]['witness'] is None])
        out[arm]=dict(stats=stats,ambiguities=alt)
    return out
if __name__=='__main__':print(json.dumps(report(),indent=1))
