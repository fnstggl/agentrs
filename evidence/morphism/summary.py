"""Exact paired terminal results and simultaneous development screens."""
from collections import Counter
import json
import numpy as np
from rheology.report import inference
from lab.graph import check
from .diagnose import units,read
from work.route import canonical,digest


def work(row):
    bills=row['bills']
    full={}
    for name,stats in bills.items():
        charged=stats.get('steps',0)
        if name.startswith('enumerate') and not stats['base']:
            filt=stats['filter']
            charged+=stats['broad']['ranking_steps']+stats['filtered']['ranking_steps']
            charged+=filt.get('refinement_edges',0)+filt.get('pair_edges',0)
        full[name]=charged
    return full


def summary():
    cases=list(units())
    charges=[work(r) for r in cases]
    pairs,results={},{}
    for k in ('compound','nested','keep','relabel'):
        records=[r for r in cases if r['kind']==k]
        table={}
        for n in ('16','32'):
            names=records[0]['results'][n].keys()
            check(all(r['results'][n].keys()==names for r in records))
            values={a:np.array([r['results'][n][a]['correct'] for r in records]) for a in names}
            for a,v in values.items():
                table[n+'/'+a]=[round(float(v.mean()/4**9*100),6),sum(r['results'][n][a]['exact'] for r in records)]
                if a not in ('live','identity','restore','reference'):
                    pairs[k+'/'+n+'/'+a]=((values['live']-v)/4**9).reshape(8,16).mean(1)
        results[k]=table
    counters=Counter()
    for a,b in zip(read('coverage'),read('necessity'),strict=True):
        counters['/'.join([a['kind'],a['stage'],b['stop']])]+=1
    bill=dict(cpu=sum(r['cpu'] for r in cases),wall=sum(r['wall'] for r in cases),
              peak=max(r['peak'] for r in cases),
              live=sum(r['bills']['live']['cpu'] for r in cases),
              replay=sum(r['audit']['cpu'] for r in cases),
              actions=sum(sum(len(w) for w,v in r['paid']) for r in cases),
              readings=sum(sum(len(v) for w,v in r['paid']) for r in cases),
              peak_screen={k:max(c[k] for c in charges) for k in charges[0]},
              exceeded=sum(any(v>10000000 for v in c.values()) for c in charges))
    return dict(source=digest(canonical(cases)),quality=results,bill=bill,coverage=counters,
                comparisons=len(pairs),intervals=inference(pairs))


if __name__=='__main__':
    print(json.dumps(summary(),sort_keys=True,separators=(',',':')))
