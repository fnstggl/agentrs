"""Paired summaries of the fixed meter study. No access to the host or the search."""
from pathlib import Path
import sys,json
import numpy as np

def report(folder):
    def read(name,h):
        return list(map(json.loads,(folder/f'{name}{h}.jsonl').read_text().splitlines()))
    kinds=['csv','lines','runs','keep','relabel']
    groups={k:[] for k in kinds}
    training=[]
    for h in range(8):
        header,*trials=read('trial',h)
        scores=read('scores',h)
        assert len(trials)==len(scores)==20 and header['history']==h
        training.append(header)
        for i,(t,s) in enumerate(zip(trials,scores)):
            k=kinds[i%5]
            assert t['kind']==k==s['kind'] and t['seed']==s['seed']==66300000+100*h+i//5
            assert s['scores']['live']==s['scores']['restored']
            groups[k].append((t,s))
    ix=np.random.default_rng(152).integers(8,size=(20000,8))
    def ci(x):
        h=np.array(x).reshape(8,4).mean(1)
        return [float(h.mean()),*map(float,np.quantile(h[ix].mean(1),[.025,.975]))]
    arms=['raw','wrong','local','scratch']
    out={}
    checks={}
    for k,rows in groups.items():
        t,s=zip(*rows)
        def q(a,n=16,stress=0):
            return np.array([r['scores'][a][str(n)][stress] for r in s])/(256 if stress else 2048)
        def best(a):
            return np.array([max([x[0] for x in z['support'][a]],default=0) for z in s])/2048
        def contrast(f):
            return {a:ci(f('prior')-f(a)) for a in arms}
        chosen,ceiling=contrast(q),contrast(best)
        acc={a:{n:[q(a,n,i).mean() for i in (0,1)] for n in ns}
             for a,ns in s[0]['scores'].items()}
        coverage={a:dict(empty=sum(not r['support'][a] for r in s),best=best(a).mean(),
                         potential=float(np.mean([max([q0[0] for q0 in r['support'][a]])-r['scores'][a]['16'][0]
                            if r['support'][a] else 0 for r in s])/2048)) for a in s[0]['support']}
        events=[e for r in t for e in r['agent']['events']]
        info=dict(activated=sum(r['codes']['active']!=r['codes']['raw'] for r in t),
                  no_finalist=sum(not r['agent']['finalists'] for r in t),
                  distinct_forecasts=sum(len(set(map(tuple,e['before']['predictions'])))>1 for e in events),
                  no_survivors=sum(e['survived']==0 for e in events),
                  no_edge=sum(r['edge'] is None for r in t),
                  same_as_cold=sum(r['graphs']['live']==r['graphs']['active'] for r in t),
                  cut_changes=sum(z['scores']['live']!=z['scores']['cut'] for z in s))
        live={n:{a:ci(q('live',n)-q(a,n)) for a in acc if str(n) in acc[a]} for n in (16,32)}
        harm=ci(q('raw')-q('active'))
        if k in ('csv','lines'):
            checks[k]=all(v[1]>0 for c in (chosen,ceiling) for v in c.values())
        if k=='runs':checks['runs']=harm[-1]<.02
        out[k]=dict(absolute=acc,proposal=coverage,prior_minus_controls=chosen,
                    prior_best_minus_controls=ceiling,raw_minus_active=harm,live_minus=live,
                    info=info,additional_refit=ci(q('live',32)-q('live')),
                    work={a:{p:sum(row['bill'][a].get(p,0) for row in t)
                          for p in ('cpu_ns','nodes','reject','forecasts') if any(p in row['bill'][a] for row in t)}
                          for a in t[0]['bill']},trial_cpu_ns=sum(row['cpu_ns'] for row in t))
    return dict(by_kind=out,training=training,necessary=checks,all_necessary=all(checks.values()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    print(json.dumps(report(Path(sys.argv[1])),indent=1))
