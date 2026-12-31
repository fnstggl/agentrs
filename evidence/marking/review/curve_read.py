"""Rebuild the common early releases and the two fresh first-success curves."""
from collections import Counter,defaultdict
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np
import torch
from marking.review import mark_math as a,search_sites as s,search_machine as vm,deploy_read

check=a.check
POINTS=(0,1,2,4,8,16,32)
BUYERS=('uniform','ent')
NAMES=tuple(s.MODELS)


def load(path,name):
    b=gzip.decompress((path/(name+'.json.gz')).read_bytes())
    values=json.loads(b)
    check(a.raw(values)==b,'canonical')
    return values


def rank(data,pair):
    # A layer at a time, leaving no hidden activation history in memory.
    if not len(data.rows):
        return [],None
    params,stamp=pair
    x=torch.from_numpy(data.feat)*8
    for layer in range(3):
        weight,bias=params[2*layer:2*layer+2]
        x=torch.addmm(bias,x,weight.T)
        if layer<2:
            x=torch.nn.functional.silu(x)
    scores=(x*16).numpy()
    sites=np.argsort(scores.ravel(),kind='stable')[:24]
    forecast=dict(model=stamp,scores=a.sha(scores.tobytes()),estimated=scores.ravel()[sites].tolist())
    return sites.tolist(),forecast


def select(data,params,note,stats):
    choices=[(data.floor,[data.flag,-1,-1,-1])]
    if len(data.rows):
        j=int(np.argmin(data.cost))
        choices.append((int(data.cost[j]),[*data.rows[j].tolist(),-1,-1]))
    sites,forecast=rank(data,params)
    offers=[dict(data.offer(q)[0],rank=j) for j,q in enumerate(sites)]
    stats['sites']+=len(sites)
    choices.extend((v['loss'],v['code']) for v in offers)
    best,code=min(choices,key=lambda t:t[0])
    digest=a.sha(dict(loss=best,offers=offers,forecast=forecast))
    check(note==dict(loss=best,sha=digest),'nomination and fragment seal')
    return code


def execute(z,code,x,y,words,target):
    graph=vm.program(z,code,'track')
    head=a.readout(vm.execute(graph,x),y) if len(x) else dict(flip=0)
    check(z['head']==head,'fit')
    pred=vm.execute(graph,words)^head['flip']
    return deploy_read.measure(pred,target)


def early(t,entry,goal,truth,curve,nets,stats,setup):
    check(set(entry['rows'])==set(curve['early'])=={'0','1','2','4','8'}
          and set(entry['logs'])=={'1','2','4','8'},'early slots')
    a.fee(curve['cost'])
    results=defaultdict(list)
    for n in POINTS[:-2]:
        p=str(n)
        x,y=t['x'][:n],t['y'][:n]
        arms=entry['rows'][p]
        scores=curve['early'][p]
        methods=('start',) if n<4 else NAMES
        check(set(arms)==set(scores)==set(methods),'early methods')
        if n:
            log=entry['logs'][p]
            check(log['prefix']==a.sha([x,y]),'scope')
        if n>=4:
            check(set(log['notes'])==set(methods),'early seals')
            data=s.Prefix(x,y)
            stats['parents']+=len(data.rows)
            stats['max_parents']=max(stats['max_parents'],len(data.rows))
            stats['all_parents']+=int(len(data.rows)==142560)
        for m in methods:
            z=arms[m]
            if n<4:
                code=[0,-1,-1,-1]
            else:
                code=select(data,nets[m],log['notes'][m],stats)
                check(code==z['code'],'binding')
                check(setup.setdefault((t['g'],m),z['load'])==z['load'],'same setup fee')
                check(z['cost']==a.total(z['load'],log['prepare'],z['selection'],z['release']),'charge')
            body=execute(z,code,x,y,goal['x'],truth)
            ok=a.fee(z['cost'],5)
            q=body['equal']/3072 if ok else 0
            check(scores[m]==dict(body,ok=ok,q=q),'early score')
            stats['early']+=1
            stats['failures']+=int(not ok)
            stats['max_kib']=max(z['cost']['kib'],stats['max_kib'])
            stats['max_cpu']=max(z['cost']['cpu'],stats['max_cpu'])
            if n<4:
                for k in NAMES:
                    results[k].append(q)
            else:
                results[m].append(q)
        if n>=4:
            del data
    return results


def endpoints(t,fit,grade,goal,truth,m,stats):
    # Use the previously checked terminal selections. Regrade the two
    # delivered byte strings, including the old one on its longer refit.
    check(t['sha']==fit['sha']==grade['sha'],'terminal join')
    values=[]
    for n,key,built in [(16,m,16),(32,m+'-cold',32),(32,m,16)]:
        z=fit['arms'][key]
        g=grade['arms'][key][str(n)]
        x,y=t['x'][:n],t['y'][:n]
        check(fit['logs'][str(built)]['prefix']==a.sha([x[:built],y[:built]]),'terminal prefix')
        check(z['sha']==g['artifact'],'terminal program')
        a.fee(g['readout'])
        cost=a.total(z['cost'],g['readout']) if n>built else z['cost']
        check(g['charge']==cost,'terminal charge')
        ok=a.fee(t['cost'],10) and a.fee(cost,5)
        body=execute(dict(z,head=g['head']),z['code'],x,y,goal['x'],truth)
        if n==built:
            check(g['head']==z['head'],'terminal sign')
        q=body['equal']/3072 if ok else 0.
        check(g['q']==q and g['ok']==ok and all(g[k]==v for k,v in body.items()),'terminal grade')
        stats['later']+=1
        stats['later_failures']+=int(not ok)
        values.append(q)
    return values


def first_success(quality,refit):
    initial=quality[0]
    first=None
    reversal=False
    for n,q in zip(POINTS,quality,strict=True):
        if first is None:
            if q>=.95:
                first=n
        elif q<.95:
            reversal=True
    # No complete 26-action order can be bought at any primitive cap through 16.
    return dict(q=quality,refit=refit,primitive=[initial for _ in POINTS[:6]],
                gain=[q-initial for q in quality],censored=first is None,reversed=reversal,
                price=a.prices(32 if first is None else first)['actions'])


def delta(left,right):
    check(len(left)==len(right)==8,'group count')
    changes=[x-y for x,y in zip(left,right)]
    center=math.fsum(changes)/8
    radius=math.sqrt(math.log(2000000.)/4)
    return [changes,100*center,100*max(-1,center-radius),100*min(1,center+radius)]


def table(records):
    cells,contrasts={},{}
    for (b,k,m),series in records.items():
        label='/'.join((b,k,m))
        scores=list(zip(*(z['q'] for z in series),strict=True))
        cells[label]=dict(points=[12.5*math.fsum(v) for v in scores],
                          refit=12.5*math.fsum(w['refit'] for w in series),
                          reversed=sum(w['reversed'] for w in series),
                          censored=sum(w['censored'] for w in series),
                          mean_cost=sum(w['price'] for w in series)/8)
        for i,n in enumerate(POINTS):
            contrasts[f'{label}/gain/{n}']=delta(scores[i],scores[0])
            if m!='live':
                prior=[w['q'][i] for w in records[b,k,'live']]
                contrasts[f'{label}/practice/{n}']=delta(prior,scores[i])
    return cells,contrasts


def read(root,store):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    s.ROOT,s.STORE=root,store
    earlyfits,curves,goals=(a.load(root,q) for q in ('early','curve','goals'))
    tapes,fits,judges,service=({b:a.load(root,p+'-'+b) for b in BUYERS} for p in
                              ('tapes','search','judged','service-grade'))
    stats,records,setup=Counter(),defaultdict(list),{}
    reversals=[]
    distribution={}
    for i,(entry,r,goal) in enumerate(zip(earlyfits,curves,goals,strict=True)):
        group,k=r['g'],r['k']
        if i%5==0:
            nets=s.weights(group-527400,False)
        check(set(r['lines'])==set(BUYERS),'two buyers')
        t=tapes['uniform'][i]
        truth=a.goals(goal)
        for b in BUYERS:
            u=tapes[b][i]
            check(u['x'][:8]==t['x'][:8] and u['y'][:8]==t['y'][:8] and
                  u['sha']==a.sha([u['x'],u['y']]) and a.fee(u['cost'],10),'tape')
            check(set(r['lines'][b])==set(NAMES),'eight paths')
            live=service[b][i]['records']['many']['cold']['8']
            check(live['prediction']==r['early']['8']['live']['prediction'],'service')
        track=early(t,entry,goal,truth,r,nets,stats,setup)
        for b in BUYERS:
            for m in NAMES:
                later=endpoints(tapes[b][i],fits[b][i],judges[b][i],goal,truth,m,stats)
                q=track[m]+later[:2]
                path=first_success(q,later[2])
                check(path==r['lines'][b][m],'trajectory')
                records[b,k,m].append(path)
                stats.update(paths=1,censored=int(path['censored']),reversed=int(path['reversed']))
                hits=[n for n,v in zip(POINTS,q) if v>=.95]
                if path['reversed']:
                    reversals.append([b,group,k,m,hits[0],
                        next(n for n,v in zip(POINTS,q) if n>hits[0] and v<.95)])
                if m=='live':
                    distribution.setdefault(b+'/'+k,[]).append(hits[0] if hits else None)
    cells,contrasts=table(records)
    earlier=len(load(root,'effects')['effects'])
    expected=dict(total=earlier+len(contrasts),cells=cells,effects=contrasts,failed=stats['failures'])
    check(expected==load(root,'learning') and expected['total']<=50000,'summary')
    stats['contrasts']=len(contrasts)
    stats['cells']=len(cells)
    stats['excludes_zero']=sum(v[2]>0 or v[3]<0 for v in contrasts.values())
    stats['prior_contrasts']=earlier
    return dict(verified=stats,live_first=distribution,reversals=reversals,
                live={k:v for k,v in cells.items() if k.endswith('/live')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--store',type=Path)
    args=p.parse_args()
    store=args.store or args.root.parent/'work/.cache/marking/learn'
    print(a.raw(read(args.root,store)).decode())
