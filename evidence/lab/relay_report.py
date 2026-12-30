"""Audit a registered development panel and summarize without modifying it."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import json
import numpy as np
from .relay_verify import audit,truth,fit,_contexts,_check
from .decide import structural

FAMILIES=('fork','bridge','alien','transplant','keep','relabel')
DRAWS=np.random.default_rng(79351).integers(0,32,size=(20000,32))


def check_history(folder,key,replay=False):
    path=Path(folder)/str(key)
    rows=list(map(json.loads,path.with_suffix('.jsonl').read_text().splitlines()))
    _check(len(rows)==18 and {(r['history'],r['i'],r['kind']) for r in rows}==
           set(product((key,),range(3),FAMILIES)), 'wrong coverage')
    for r in rows:
        audit(r,clean=True)
        _check([len(x) for x,_ in r['data']]==[5]*8+[6]*8+[7]*16, 'wrong length')
        _check(sum(not e.get('passive') for e in r['events'])==r['work']['grow']['paid'],
               'purchase count')
    if replay:
        from .relay_trial import study
        def strip(x):
            if isinstance(x,list):
                return [strip(y) for y in x]
            if isinstance(x,dict):
                return {k:strip(v) for k,v in x.items() if not k.endswith('_ns') and k!='maxrss_kb'}
            return x
        new=[]
        bill=study(key,3,new.append)
        orig=json.loads(path.with_suffix('.bill').read_text())
        _check(strip(orig)==strip(json.loads(json.dumps(bill))), 'cost or practice mismatch')
        _check(strip(rows)==strip(json.loads(json.dumps(new))), 'trajectory mismatch')
    print(key, 'replayed' if replay else 'audited',len(rows),flush=True)


def eight(r):
    # No dependence on the later buyer's state, forecasts or actions.
    init=r['data'][:8]
    unseen=set(range(256))-{c for word,_ in init for c in _contexts(word)}
    gold=int(r['truth'],16)
    quality={}
    for name,q in r['early']['arms'].items():
        v=truth(q)
        labels=fit(q,init)
        quality[name]=sum(labels[(v>>c)&1]==((gold>>c)&1)
                          for c in unseen)/len(unseen)
    return quality


def interval(values):
    a=np.asarray(values).reshape(32,3).mean(axis=1)
    l,u=np.quantile(a[DRAWS].mean(axis=1),[.025,.975])
    return [float(x) for x in (a.mean(),l,u)]


def avg(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in rows[0]}


def panel(rows,live):
    return dict(quality=avg(rows),difference={arm:interval([r[live]-r[arm] for r in rows])
         for arm in rows[0] if arm!=live},worst_history=float(min(
         np.array([r[live] for r in rows]).reshape(32,3).mean(axis=1))))


def report(folder):
    allrows=[]
    bills=[]
    for key in range(600,632):
        path=Path(folder)/str(key)
        bills.append(json.loads(path.with_suffix('.bill').read_text()))
        rows=list(map(json.loads,path.with_suffix('.jsonl').read_text().splitlines()))
        _check(len(rows)==18 and {(r['history'],r['i'],r['kind']) for r in rows}==
               set(product((key,),range(3),FAMILIES)), 'incomplete panel')
        allrows.extend(sorted(rows,key=lambda r:r['i']))
    restart=[1.,1.]
    library=[1.,1.]
    harm=[]
    edge=True
    comparisons={}
    costs={}
    for kind in FAMILIES:
        group=[r for r in allrows if r['kind']==kind]
        cmp=comparisons[kind]={}
        cmp['initial_all']=float(np.mean([r['initial'] for r in group]))
        cmp['all_buyers']={k:avg([dict(q16=r['alternatives'][k]['quality'],
                q32=r['alternatives'][k]['late'],purchases=r['work'][k]['paid'])
                for r in group]) for k in ('blind','cut','plain')}
        cmp['at_stop_same_truth']=sum(truth(r['graph'])==truth(r['arms']['16']['stop_restart'])
                                     for r in group)
        cmp['active_purchases']=sum(r['work']['grow']['paid'] for r in group)
        cmp['empty_at_stop']=sum(r['work']['grow']['left']==0 for r in group)
        cmp['new_required']=sum(r['invented'] for r in group)
        cmp['cross']=avg([{k:v for k,v in r['cross'].items() if k!='reverse'} for r in group])
        costs[kind]={k:sum(r['work'][k]['cpu_ns'] for r in group)/1e9 for k in group[0]['work']}
        for j,k in enumerate(('16','32')):
            p=panel([r['unseen'][k] for r in group],'live')
            p['uniform']=avg([r['scores'][k] for r in group])
            p['perfect']=sum(r['scores'][k]['live']==1. for r in group)
            cmp[k]=p
            diff=p['difference']
            if kind in FAMILIES[:4]:
                restart[j]=min(restart[j],*(diff[t][1] for t in
                    ('restart','restart16','stop_restart','universal','backoff')))
                library[j]=min(library[j],diff['library'][1],diff['library16'][1])
                edge &= (diff['cut'][1]>0 and diff['restore']==[0.]*3
                    and p['quality']['cut']<=max(p['quality']['restart'],p['quality']['library']))
            else:
                harm.append(max(-z[1] for z in diff.values()))
    receivers=[r for r in allrows if r['kind']=='transplant']
    early=[eight(r) for r in receivers]
    transfer=panel(early,'own')
    transfer['uniform']=avg([r['early']['scores'] for r in receivers])
    transfer['all_positive']=all(z[1]>0 for z in transfer['difference'].values())
    transfer['late_backoff']={k:panel([{n:r['unseen'][k][n]
        for n in ('backoff','removed','swapped','universal')} for r in receivers],
        'backoff') for k in ('16','32')}
    stats=Counter()
    equal=[]
    for r,score in zip(receivers,early):
        d=r['handoff']
        stats['redrawn_is_new']+=d['actual'] not in d['old']
        stats['admitted']+=bool(d['new'])
        stats['novel_recovered']+=d['actual'] in d['new']
        stats['novel_used']+=d['actual'] in d['new'] and d['actual'] in d['used']
        if d['own_wirings']==d['other_wirings']:
            equal.append(score)
            stats['equal_size']+=1
        for n in ('own','removed','swapped'):
            stats[n+'_fallback']+=not r['work'][n+'8']['support']
    transfer['provenance']=dict(stats)
    transfer['equal_size_descriptive']=avg(equal) if equal else None
    return dict(recipients=len(allrows),panels=comparisons,transfer=transfer,
                gate=dict(restart=restart,library=library,harm=harm,edge=edge,
                          signal=structural(restart,library,harm,edge),
                          promoted=False),
                costs=dict(arm_cpu_seconds=costs,
                    practice_seconds=sum(b['cpu_ns'] for b in bills)/1e9,
                    whole_trial_cpu_seconds=sum(b['total_cpu_ns'] for b in bills)/1e9,
                    largest_process_rss_kib=max(b['maxrss_kb'] for b in bills)))


if __name__=='__main__':
    if len(sys.argv)>2:
        check_history(sys.argv[1],int(sys.argv[2]),'--replay' in sys.argv)
    else:
        print(json.dumps(report(sys.argv[1]),indent=2,sort_keys=True))
