"""Posterior effects on the actual input lists. Never consult their outcomes."""
from collections import defaultdict
from time import process_time
import base64
import json
import lzma
import sys
import numpy as np
from lab.graph import check
from work.route import commit_once,canonical
from . import exact,model,host,compile as graph,tally
from .active_bound import posterior
from .buyer import sha

FOCUS=('credit','single','direct','plan','pair')
ROOT=tally.ROOT
TMP=ROOT/'.cache'


def evaluate(stats,paid,later,words,early):
    truth=posterior(stats,paid)
    bank,weights=stats['witnesses'],stats['weights']
    keys=[(g[2],exact.masks(g)) for g in bank]
    check(len(bank)==len(truth))
    total=sum(weights)
    counts=model.predict(bank,words)
    chosen=model.predict([early],words)[0]
    check(counts.min()>=0 and counts.max()<=48)
    def measure(rows):
        j,_=exact.select([keys[i] for i in rows],[weights[i] for i in rows])
        best=rows[j]
        bins=np.zeros((49,len(words)),dtype='i8')
        columns=np.arange(len(words))
        for i in rows:
            bins[counts[i],columns]+=weights[i]
        check(np.all(bins.sum(axis=0)==sum(weights[i] for i in rows)))
        return best,(bins.max(axis=0),bins[counts[best],columns],bins[chosen,columns])
    groups=defaultdict(list)
    for i,answer in enumerate(model.predict(bank,later).tolist()):
        groups[tuple(answer)].append(i)
    selected,first=measure(list(range(len(bank))))
    check(selected==stats['selected'])
    final=np.zeros((3,len(words)),dtype='i8')
    picks=[]
    for replies,ids in groups.items():
        j,a=measure(ids)
        final+=a
        picks.append(dict(ids=ids,choice=j,replies=list(replies)))
    check(np.array_equal(first[2],final[2]) and np.all(first[0]<=final[0]))
    def score(index):
        def count(vector):
            return sum(map(int,vector[index]))
        return dict(total=total*512,live=count(first[2]),medoid=count(first[1]),
          optimal=count(first[0]),late_fit=count(final[1]),late_optimal=count(final[0]))
    return dict(branches=picks,iid=score(slice(512)),smooth=score(slice(512,None)))


def trial(k,h,b,a,f):
    t=process_time()
    rows,head=graph.normalize(a['paid'])
    check(head==0 and f['keep'] is False and f['paid']==sha(rows) and a['lock']['seal']==sha(f))
    stats=f['exact']['stats']
    extra=None
    if not stats['complete']:
        raw,extra=exact.solve(rows,trials=100_000_000,reverse=50_000_000,cap=256,units=0)
        stats=extra
    values=None
    if stats['complete']:
        values=evaluate(stats,rows,host.public(h)[2],host.goals(h),f['raw']['pooled'])
    return dict(group=h,kind=k,buyer=b,paid=sha(rows),complete=stats['complete'],count=stats['count'],
                 extra=extra,values=values,cpu=process_time()-t)


def run(h):
    check(h in tally.PANEL)
    results=[]
    for k in ('dose','recovery'):
        for b in FOCUS:
            a=json.loads((TMP/f'measure-{h}-{k}-{b}-16.json').read_bytes())
            f=json.loads((TMP/f'mfit-{h}-{k}-{a["lock"]["paid"]}.json').read_bytes())['fit']
            p=TMP/f'resolve-{h}-{k}-{b}.json'
            if not p.exists():
                commit_once(p,canonical(trial(k,h,b,a,f)))
            row=json.loads(p.read_bytes())
            check(row['paid']==sha(a['paid']))
            results.append(row)
            print(h,k,b,row['complete'],row['count'],round(row['cpu'],2),flush=True)
    commit_once(ROOT/f'resolve-{h}.xz.b64',base64.b64encode(lzma.compress(canonical(results)))+b'\n')


def summary():
    data=defaultdict(list)
    cpu=0.
    trials=0
    for h in tally.PANEL:
        raw=(ROOT/f'resolve-{h}.xz.b64').read_bytes().strip()
        results=json.loads(lzma.decompress(base64.b64decode(raw,validate=True)))
        cases={r['kind']:r for r in tally.read(h)}
        check([(r['kind'],r['buyer']) for r in results]==[(k,b) for k in ('dose','recovery') for b in FOCUS])
        for r in results:
            k,b=r['kind'],r['buyer']
            case=cases[k]
            a=case['paths'][b]['before']
            f=case['fits'][r['paid']]
            check(r['group']==h and sha(a['paid'])==r['paid'])
            stats=r['extra'] or f['exact']['stats']
            check(stats['complete']==r['complete'] and stats['count']==r['count'])
            if r['complete']:
                check(evaluate(stats,a['paid'],host.public(h)[2],host.goals(h),f['raw']['pooled'])==r['values'])
            if r['extra']:
                trials+=r['extra']['trials']
            cpu+=r['cpu']
            data[k+'/'+b].append(r)
    out={}
    for name,rr in data.items():
        known=[v['values'] for v in rr if v['complete']]
        missing=8-len(known)
        cell=out[name]=dict(missing=missing,extra=sum(x['extra'] is not None for x in rr),
                          counts=[x['count'] if x['complete'] else None for x in rr])
        for key in ('iid','smooth'):
            fields=('live','medoid','optimal','late_fit','late_optimal')
            sums={n:sum(r[key][n]/r[key]['total'] for r in known) for n in fields}
            intervals={n:[v/8,(v+missing)/8] for n,v in sums.items()}
            d=sums['late_fit']-sums['optimal']
            intervals['late_minus_ceiling']=[(d-missing)/8,(d+missing)/8]
            d=sums['late_optimal']-sums['optimal']
            intervals['information']=[d/8,(d+missing)/8]
            cell[key]=intervals
    return dict(cells=out,cpu=cpu,extra_trials=trials)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    if sys.argv[1]=='summary':
        print(canonical(summary()).decode())
    else:
        for i in map(int,sys.argv[1:]):
            run(i)
