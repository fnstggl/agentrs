"""Post-selection diagnostics only. Uses host truth. Never imported by the learner."""
from pathlib import Path
import json,sys
from collections import Counter
from .fieldgate import world,words,proposals,refit,geometry,Meter,quality,digest
from .retain import pool,fit
from .graph import check


def dissect(z):
    seed=z['seed']
    base,run,data,hidden=world(seed,z['kind'])
    for t in range(8):
        path=z['path']
        j=path[t] if t<len(path) else None
        w=proposals(seed,t)[j or 0]
        data.append((w,run(w)))
    check(digest(data)==z['observed'])
    g=z['graphs']['live']
    # Enumerate all redirects to existing states, even ones never proposed.
    t=pool(dict(graph=g))
    h=dict(graph=g,labels=[0]*len(g))
    s=fit(t,data,h,Counter())
    errors=s.err
    current=z['live']['q16']
    strict=tie=all_best=current
    for i in range(1,len(t)):
        c=dict(graph=t[i,:-1].tolist(),labels=s.labels[i,:-1].tolist())
        q=quality(c,hidden)[0]
        all_best=max(all_best,q)
        if errors[i]<errors[0]:
            strict=max(strict,q)
        if errors[i]==errors[0]:
            tie=max(tie,q)
    supplied=refit(geometry(hidden),data,Meter())
    extra=[(w,run(w)) for w in words(seed,7,16)]
    later=refit(geometry(hidden),data+extra,Meter())
    folded=refit(geometry(dict(graph=g)),data+extra,Meter())
    # Does the selected geometry still contradict a prefix after refitting?
    def conflicts(c):
        n=0
        for w,obs in data+extra:
            state=0
            n+=int(c['labels'][0]!=obs[0])
            for a,y in zip(w,obs[1:]):
                state=c['graph'][state][a]
                n+=int(c['labels'][state]!=y)
        return n
    return dict(seed=seed,full_fit=not bool(errors[0]),exact=z['live']['e16'],
                state_added=len(g)>len(base['graph']),changes=len(z['edits']),
                conflict16=int(errors[0]),conflict32=conflicts(folded),
                current=current,after_refit=z['live']['q32'],local=all_best,tied=tie,strict=strict,
                true_graph16=quality(supplied,hidden)[0],true_graph32=quality(later,hidden)[0])


def report(root):
    out={}
    for k in ('compound','nested','keep','relabel'):
        files=sorted(Path(root).glob('pg2_?_'+k+'.jsonl'))
        rows=[r for path in files for r in map(json.loads,path.read_text().splitlines())]
        check(len(rows)==128)
        arms={a:dict(cpu_ms=sum(z['work'][a].get('cpu_ns',0) for z in rows)/1e6,
                     buys=sum(z['work'][a].get('words',0) for z in rows),
                     attempted=sum(z['work'][a].get('attempted',0) for z in rows),
                     rejected=sum(z['work'][a].get('rejected',0) for z in rows),
                     traversals=sum(z['work'][a].get('traversals',0) for z in rows))
              for a in rows[0]['work']}
        out[k]=dict(work=arms)
        if k in ('keep','relabel'):
            continue
        d=[dissect(r) for r in rows]
        out[k].update(average={n:sum(x[n] for x in d)/len(d) for n in d[0] if n!='seed'},
                      wrong_but_consistent=sum(x['full_fit'] and not x['exact'] for x in d),
                      wrong_but_consistent32=sum(not x['conflict32'] and not r['live']['e32'] for x,r in zip(d,rows)),
                      improvable=sum(x['local']>x['current'] for x in d),
                      strict_improvable=sum(x['strict']>x['current'] for x in d),records=d)
    return out


if __name__=='__main__':
    print(json.dumps(report(sys.argv[1]),indent=2))
