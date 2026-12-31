"""Read sealed choices and use the supplied graph and meter only for assessment."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from runoff import host
from lab import runoff as vm
if __package__:
    from .flood_buy import canonical
else:
    from flood_buy import canonical


def require(test):
    if not test:
        raise ValueError('flood replay')


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def assess(spec,x,goals,measured,mean,prefixes):
    graph=vm.build(*spec)
    raw=graph.dump()
    readings=vm.feature(raw,x+goals)
    check=np.array([host.detail((*spec,1.),w)[1] for w in x+goals])
    require(np.array_equal(readings,check))
    require([graph.run(w)[-1] for w in x]==readings[:len(x)].tolist())
    lookup=[len(n[-1]) for n in graph.ops if n[0]=='gather']
    charge=len(graph.ops)+sum(lookup)+sum(op[-1] for op in graph.ops if op[0]=='repeat')
    require(charge<=65536 and max(lookup,default=0)<=16384)
    result=dict(sha=sha256(raw.encode()).hexdigest(),nodes=len(graph.ops),cells=len(graph.initial),
                charge=charge,size=len(raw),table=max(lookup,default=0),grades={})
    for n in prefixes:
        fitted=vm.fit(readings[:n],measured[:n])
        pred=fitted*readings[len(x):]
        hits,absolute=vm.quality(pred,mean)
        result['grades'][str(n)]=dict(slope=fitted,hits=hits,absolute=absolute,sha=digest(pred.tolist()))
    return result


def trial(row):
    key,kind,tape=row['key'],row['kind'],row['record']
    truth=host.source(key,kind)
    port=host.port(truth,key)
    x,y=tape['x'],tape['y']
    require(len(x)==len(y)==32 and x[:2]==[[4],[22]] and [port(w) for w in x]==y)
    settings={}
    for s in ('16','32'):
        spec=tape['choices'][s]
        n=int(s)
        paid=list(zip(x[:n],y[:n]))
        require(row['locks'][s]==digest([paid,spec]))
        tokens=sum(map(len,x[:n]))
        require(row['charges'][s]==dict(tokens=tokens,resets=n,settings=3*tokens,replies=n))
        k,c,p=spec
        settings[s]=dict(mode=(k==kind),links=sum(t in truth[2] for t in p),
                         units=sum(abs(a-b) for a,b in zip(c,truth[1])))
    goals=host.goals(key)
    expected=[host.detail(truth,w)[1] for w in goals]
    privileged=[kind,truth[1],truth[2]] if kind in ('Direct','Transit') else [kind,[],[]]
    args=(x,goals,y,np.asarray(expected))
    results={s:assess(spec,*args,[16,32] if s=='16' else [32])
             for s,spec in tape['choices'].items()}
    results['given']=assess(privileged,*args,[16,32])
    return dict(key=key,kind=kind,settings=settings,mean=digest(expected),graphs=results)


def run(records):
    require([(v['key'],v['kind']) for v in records]==[(g,k) for g in range(82100,82108)
            for k in ('Keep','Flip','Local','Direct','Transit')])
    rows=[trial(v) for v in records]
    summary={}
    for k in ('Keep','Flip','Local','Direct','Transit'):
        cases=[r for r in rows if r['kind']==k]
        total=Counter()
        for v in records:
            if v['kind']==k:
                total.update(v['charges']['32'])
        summary[k]=dict(cost=total)
        for label,model,cap in [('start','16','16'),('frozen','16','32'),('fresh','32','32'),
                                ('given16','given','16'),('given32','given','32')]:
            grades=[r['graphs'][model]['grades'][cap] for r in cases]
            summary[k][label]=dict(hits=sum(g['hits'] for g in grades),
                                   absolute=sum(g['absolute'] for g in grades),
                                   by_group=[g['hits'] for g in grades])
    return dict(tapes=digest(records),summary=summary,rows=rows)


if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('flood_tapes.json')
    print(canonical(run(json.loads(path.read_text()))))
