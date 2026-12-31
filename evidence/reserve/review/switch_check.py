"""Independent checks of reservations with block proposals on six fixed panels."""
from collections import Counter,defaultdict
import argparse
import json
from pathlib import Path
import sys

from reserve.review import bench_check as c,guided_read as prev
if __package__:
    from . import switch_oracle as oracle
else:
    import switch_oracle as oracle
r,h,bank,check=oracle.r,oracle.h,oracle.bank,oracle.check


def ledger(log,parent,x,y):
    active=parent['bank'][:6]
    kinds=Counter(row[0] for row in active)
    check(kinds.keys()<={1,2},'structural parent')
    forms=oracle.search.observations(x,y)
    rates={j:oracle.search.forms(forms,j+8)[0] for j in (1,2)}
    s=log['search']
    scored=s['scored_ranks']
    check(s['problems']==sum(rates.values()),'both objectives')
    blocks=135*len(active)
    live=blocks-log['blocked']
    offers=log['offers']
    check(log['blocks']==blocks and 0<=live<=blocks and log['attempts']==2*live and
          live<=offers<=127*live and (offers-live)%2==0,'neighborhood extent')
    check(0<=log['triple']<=log['multi']<=offers and
          0<=log['more']<=log['accepted']<=live and log['more']<=log['multi'] and
          0<=log['changed']<=live and (log['weight'] or not log['changed']),'edits')
    check(log['tape']==oracle.endstate(len(x),blocks,log['blocked']),'shuffle and samples')
    evaluations=offers+len(active)
    if len(kinds)==1 or rates[1]==rates[2]:
        check(scored==evaluations*rates[next(iter(kinds))],'term multiplicity')
    else:
        # Infer the only possible integer split between two per-law rates.
        forest,remainder=divmod(scored-evaluations*rates[2],rates[1]-rates[2])
        check(not remainder,'mixed term lattice')
        for mode,n in [(1,forest),(2,evaluations-forest)]:
            check(max(0,135*kinds[mode]-log['blocked'])<=n-kinds[mode]<=127*135*kinds[mode],
                  'per-mode offers')
    check(len(parent['bank'])<=log['fits']<=len(parent['bank'])+2*live and
          len(log['bank'])==min(log['fits'],72) and s['fit_frames']==14*len(x)*log['fits']
          and s['goal_frames']==(4608*len(log['bank']) if len(log['bank'])>1 else 0),
          'retention and replays')
    check(not any(v for k,v in s.items() if k not in
                  {'fit_frames','goal_frames','problems','scored_ranks'}),'unrelated work')
    return Counter(active=1,starts=len(active),mixed=int(len(kinds)>1),blocks=blocks,
          blocked=log['blocked'],attempts=2*live,offers=offers,multi=log['multi'],
          triple=log['triple'],sampled=log['accepted'],more=log['more'],changed=log['changed'],
          fits=log['fits'],evaluations=evaluations,rank_terms=scored,
          replay_frames=s['fit_frames'],proxy=s['goal_frames'])


def prices(model,parent):
    r.same(model['parent_cost'],parent['cost'],'initial fit includes emission')
    a,b=parent['cost'],model['repair']
    r.same(model['fit'],dict(cpu=a['cpu']+b['cpu'],wall=a['wall']+b['wall'],
               kib=max(a['kib'],b['kib'])),'repair plus complete parent')
    c.charge(model)


def choose(key,t,model,log,parent,seed,n,mode):
    x,y=t['x'][:n],t['y'][:n]
    check(log['parent']==r.digest(parent) and
          log['prefix']==parent['prefix']==r.digest([x,y]),'paid history and parent')
    check(log['identity'] is (seed['kind']=='single'),'choice branch')
    old_models,old_price=bank.programs(parent['bank'])
    check(old_models[parent['main']]==h.model(seed['kind'],seed['jobs']) and
          old_price[0,0]==parent['best'],'initial model binding')
    if log['identity']:
        check(model['raw']==seed['raw'] and log['main']==parent['main'] and
              log['bank']==parent['bank'] and log['best']==parent['best'],'identity branch')
        count=Counter(identity=1)
    else:
        for k in ('prior','logits','guide','minimum','maximum','spread'):
            r.same(log[k],parent[k],'prior identity')
        check(log['weight']==(.45 if mode in ('joint','scramble') else 0.),'guide use')
        count=ledger(log,parent,x,y)
    models,costs=bank.programs(log['bank'])
    paid,replay=bank.run(models,x,y)
    check((replay==costs).all() and log['best']==costs[0,0]<=parent['best'],'retained ranks')
    main=bank.main_choice(models,costs[:,0],parent['modulo'])
    chosen=h.model(model['kind'],model['jobs'])
    check(main==log['main'] and models[main]==chosen and
          h.evaluate(x,chosen)==paid[main].tobytes(),'selected member and Hall decisions')
    count.update(calls=1,retained=len(models),medoid_nonfirst=int(main>0),
                 program_change=int(seed['raw']!=model['raw']),positive_before=int(parent['best']>0),
                 lower=int(log['best']<parent['best']),
                 repaired=int(log['best']==0 and parent['best']>0),positive_after=int(log['best']>0))
    return count


def method(root,name,mode,tapes,held,previous,results,comparisons,seen):
    tag=mode+'-'+name
    source=oracle.SOURCE[mode]
    logs,scores,parents,old=[r.read(root,k) for k in
        (tag,'go-'+tag,source+'-'+name,'go-'+source+'-'+name)]
    locks=previous['buyers'][name]['tables'][source]
    check(r.digest(list(parents.values()))==locks['fit'] and
          r.digest(list(old.values()))==locks['grade'],'audited parent archives')
    cost=defaultdict(list)
    totals={str(n):Counter() for n in (16,32)}
    for key,t in tapes.items():
        check(all(v[key]['sha']==t['sha'] for v in (parents,logs,scores,old)),'shared tape')
        d=logs[key]
        reported=scores[key]['arms']
        check(set(d['log'])=={'16','32'} and
              set(d['arms'])==set(reported)=={mode,mode+'-cold'},'coverage')
        for n,suffix in ((16,''),(32,'-cold')):
            arm=mode+suffix
            prevname=source+suffix
            model=d['arms'][arm]
            seed=parents[key]['arms'][prevname]
            prices(model,seed)
            w=d['log'][str(n)]
            original=parents[key]['log'][str(n)]
            work=choose(key,t,model,w,original,seed,n,mode)
            signature=(mode,w['prefix'],w['parent'])
            value=r.digest([w,model['raw']])
            check(seen.setdefault(signature,value)==value,'same inputs')
            selected,_,_=c.deploy(key,t,held[key],model,reported[arm],arm)
            results[key][arm]=selected
            before=old[key]['arms'][prevname]
            work.update(graphs=1,grades=len(selected),invalid=sum(not s['passed'] for s in selected.values()))
            totals[str(n)].update(work)
            for part in ('repair','parent_cost','emission','cost'):
                cost[part].append(model[part])
            cost['grade'].extend(row['cost'] for row in reported[arm].values())
            for cap,outcome in selected.items():
                stage='cold' if suffix else ('freeze' if cap=='16' else 'refit')
                delta=round(3072*(outcome['q']-before[cap]['q']))
                comparisons[mode,key[1],stage].append([key[0],delta])
    return dict(fit=r.digest(list(logs.values())),grade=r.digest(list(scores.values())),
                counts=totals,meter={p:r.timing(rows) for p,rows in cost.items()})


def examples(root,cache):
    weights=bank.states(root,cache)
    cases=[]
    for mode,name,g,k,n in oracle.CASES:
        src=oracle.SOURCE[mode]
        data,old,fit=[r.read(root,s+'-'+name)[g,k] for s in ('tapes',src,mode)]
        parent=old['log'][str(n)]
        w=fit['log'][str(n)]
        x,y=data['x'][:n],data['y'][:n]
        guidance=bank.guide(weights,g,src,x,y,parent)
        if guidance is None and w['weight']:
            continue
        report=oracle.replay(x,y,parent['bank'],guidance,w['weight'],w)
        cases.append(dict(mode=mode,buyer=name,g=g,k=k,n=n,**report))
    return cases


def deltas(entries):
    totals=Counter()
    for g,change in entries:
        totals[g]+=change
    return dict(wins=sum(v>0 for _,v in entries),losses=sum(v<0 for _,v in entries),
                sum=sum(totals.values()),by_history=[totals[g] for g in h.GROUPS])


def read(root,cache):
    prior=json.loads((root/'review'/'guided_read.json').read_bytes())
    held,ledger=r.cases(root)
    seen,records={},{}
    comparison=defaultdict(list)
    total=Counter()
    for name in prev.BUYERS:
        tapes,meta=r.tapes(root,name)
        check(meta['sha']==prior['buyers'][name]['data'],'paid archive')
        units,_=prev.baseline(root,name,tapes,held)
        rows={mode:method(root,name,mode,tapes,held,prior,units,comparison,seen)
              for mode in oracle.SOURCE}
        for row in rows.values():
            for counts in row['counts'].values():
                total.update(counts)
        records[name]=dict(sha=meta['sha'],units=r.digest(list(units.values())),
                           modes=rows,summary=prev.summary(units))
        print('verified',name,file=sys.stderr,flush=True)
    return dict(totals=total,buyers=records,goals=ledger['sha'],replays=examples(root,cache),
         comparisons={'.'.join(key):deltas(v) for key,v in comparison.items()},inputs=len(seen))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--frozen',type=Path)
    args=ap.parse_args()
    print(r.canonical(read(Path('reserve'),args.frozen)).decode())
