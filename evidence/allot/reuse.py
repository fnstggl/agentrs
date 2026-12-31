"""Only a local predicate and its signed comparison vectors cross the catalog boundary."""
import json
import sys
import numpy as np
from random import Random
from work.route import canonical,commit_once,digest,require
from . import host
from .design import schedule
from .collect import read,measure,CACHE,ROOT
from .judge import check,evaluate
from lab.allot_rule import emit
from lab.allot import execute,refit


def send(m):
    require(m['kind']=='induced' and m['edit']=='none','no donor projection')
    return dict(rule=m['rule'],v=m['v'])


def map_to(v,order):
    return [[w[j] for j in ix] for w,ix in zip(v,order,strict=True)]


def recipient(g,k):
    s = host.site(g,k)
    r = Random(g+3100000)
    order = [r.sample(range(8),8) for _ in range(2)]
    d = dict(k=k,v=map_to(s['v'],order),sign=-s['sign'],
             offset=r.uniform(6,10),scale=r.uniform(2,3))
    return order,d


def acquire(g,k):
    order,s = recipient(g,k)
    noise = Random(g+3200000)
    x = schedule('blocks')[:8]
    for q in x:
        host.validate(q,(6,6))
    y = [host.clean(s,q)+noise.gauss(0,.18) for q in x]
    return order,x,y


def bind(payload,order,x,y):
    from .sites import observations,infer
    from .ep_learn import restore
    r,z,p,info = observations(x,y)
    w,trace,_,_ = infer(restore('trained',10000),z,p,6,True)

    def train(rule,v):
        graph = emit(rule,v)
        raw = graph.dump().encode()
        a = execute(raw.decode(),x)
        head = refit(a,y)
        loss = float(np.sum((head[0]+head[1]*a-y)**2))
        return dict(rule=rule,v=v,loss=loss,sha=digest(raw),bytes=len(raw))
    local = train(r,w)
    raw = canonical(payload)
    delivered = json.loads(raw)
    proposed = train(delivered.get('rule',r),map_to(delivered['v'],order) if 'v' in delivered else w)
    take = proposed['loss']<=local['loss']+1
    return dict(local=local,proposed=proposed,accept=take,chosen=proposed if take else local,
                packet=payload,wire=len(raw),estimate=trace['retained'])


def trial(g,k,donors):
    from .evidence import rules
    (order,x,y),c = measure(acquire,g,k)
    m = donors[g,k]['caps']['16']['models']['live']
    intact = send(m)
    require(digest(emit(intact['rule'],intact['v']).dump().encode())==m['sha'],'source')
    wrong = [[-v for v in a] for a in intact['v']]
    rival = next(r for r in rules() if list(r)!=intact['rule'])
    other = 197100+(g-197100+1)%8
    packets = dict(intact=intact,deleted={},none={},wrong=dict(intact,v=wrong),
                   timing=dict(rule=intact['rule']),weights=dict(v=intact['v']),
                   misleading=send(donors[other,k]['caps']['16']['models']['live']),
                   opposite=dict(intact,rule=rival),restore=intact)
    cases = {}
    for name,item in packets.items():
        z,cost = measure(bind,item,order,x,y)
        cases[name] = dict(**z,cost=cost)
    require(cases['restore']['chosen']==cases['intact']['chosen'] and
            cases['none']['chosen']==cases['deleted']['chosen'],'reinsertion')
    return dict(g=g,k=k,x=x,y=y,order=order,price=host.costs(x),cost=c,models=cases,
                donor=m['sha'],donor_fit=donors[g,k]['caps']['16']['cost'])


def grade(t):
    g,k = t['g'],t['k']
    _,s = recipient(g,k)
    items = host.goals(g+3300000)
    old = host.goals(g)
    require(not any(item in old for item in items),'recipient overlap')
    target = [host.clean(s,item) for item in items]
    scores = {}
    for key,m in t['models'].items():
        best = m['chosen']
        raw = emit(best['rule'],best['v']).dump()
        require(digest(raw.encode())==best['sha'],'selected')
        q = evaluate(raw,t['x'],t['y'],items,target)
        good = check(m['cost'],15) and check(t['cost'],30) and check(t['donor_fit'],15)
        scores[key] = dict(**q,eligible=good,credit=q['hits'] if good else 0)
    require(scores['intact']==scores['restore'] and scores['none']==scores['deleted'],'restored')
    return dict(g=g,k=k,scores=scores,goals=digest(canonical(items)),target=target)


def run(step):
    require(step in ('bind','grade'),'phase')
    folder = CACHE/'reuse'/step
    folder.mkdir(parents=True,exist_ok=True)
    if step=='bind':
        donors = read('sites','challenge')
    else:
        records = json.loads((ROOT/'recipient-bind.json').read_bytes())
        donors = {(r['g'],r['k']):r for r in records}
    out = []
    for g in range(197100,197108):
        for k in host.LAWS[3:]:
            path = folder/f'{g}-{k}.json'
            if not path.exists():
                if step=='bind':
                    t = trial(g,k,donors)
                else:
                    t,c = measure(grade,donors[g,k])
                    t.update(cost=c)
                commit_once(path,canonical(t))
            data = json.loads(path.read_bytes())
            require((data['g'],data['k'])==(g,k),'recipient')
            out.append(data)
    commit_once(ROOT/f'recipient-{step}.json',canonical(out)+b'\n')
    if step=='grade':
        for k in host.LAWS[3:]:
            print(k,{a:sum(r['scores'][a]['credit'] for r in out if r['k']==k)
                     for a in out[0]['scores']})


if __name__=='__main__':
    run(sys.argv[1])
