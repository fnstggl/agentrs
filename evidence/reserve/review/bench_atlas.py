"""Atlas adherence, complete late Fill supports and D01 grade verification."""
from collections import Counter,defaultdict
import math
from pathlib import Path
import sys

if __package__:
    from . import atlas_support as a,bench_check as c,bench_search as search
else:
    import atlas_support as a,bench_check as c,bench_search as search

h,r,check = c.h,c.r,c.check


def meter(t,n,w,template,choice=None):
    buyer=choice is None
    s,wk=w['search'],w['atlas']
    cap,keep=(65000,64) if buyer else (360000,176)
    x=t['x'][:n]
    y=t['y'][:n]
    d=template.digest()
    r.same({k:wk[k] for k in d},d,'anonymous endpoint domains')
    check((w['prefix'],w['invert'],wk['node_cap'],wk['pool_limit'])==(n,y[0][0],cap,keep),
          'conditioning and caps')
    check(0<=wk['assignments']<=wk['nodes']<=cap and wk['pruned']>=0 and
          (not wk['stopped'] or wk['nodes']==cap) and
          wk['enumerated']+wk['limited']+wk['stopped']<=1,'branch counts')
    check(wk['direct_frames']%14==0 and
          wk['assignments']<=wk['direct_frames']//14<=wk['assignments']*n,'direct replay bounds')
    first=c.vm.released(**w['first'])
    truths=b''.join(h.display(row,w['invert']) for row in y)
    if w['used_rank']:
        check(buyer and not wk['limited'] and not wk['assignments'],'fallback')
        search.counters(w,search.observations(x,y),True)
        error=sum(v!=z for v,z in zip(truths,h.evaluate(x,first),strict=True))
        objective=(error if first[0]=='single' else
                   search.objective(first,search.observations(x,y)))
        check(objective==w['best'],'rank fallback')
    else:
        check(wk['recognized'] and not s['paths'] and not w['modulo'] and
              w['fits']==w['retained']==w['exact'] and 1<=w['fits']<=keep and
              w['fits']<=wk['assignments'] and w['best']==0 and
              s['fit_frames']==n*14*w['fits'] and wk['limited']==int(w['fits']==keep),
              'retained programs')
        for m in [first] if buyer else [first,choice]:
            check(m[0]=='fill' and len(set(m[1]))==24 and h.evaluate(x,m)==truths and
                  all(p in template.domains[j] for j,p in enumerate(m[1],1)),'paid witness')
    if buyer:
        phase,word=template.offer()
        question=t['x'][n]
        check(phase==w['phase'] and (word is None or question==word),'committed offer')
        check(w['offers']==(1180 if phase==2 else 1) and
              s['menu_words']==w['offers']+int(phase==2) and
              s['menu_frames']==14*s['menu_words']*w['retained'] and s['goal_frames']==0,
              'query work')
        check(len(w['p'])==14 and all(0<=v<=1 and (j or v==w['invert'])
                  for j,v in zip(question,w['p'])),'forecast range')
    else:
        check(not w['paid_errors'] and not s['menu_frames'] and not s['menu_words'] and
              0<=w['choice_index']<w['retained'] and (w['choice_index'] or first==choice) and
              s['goal_frames']==(0 if w['retained']==1 else 192*24*w['retained']),
              'choice bounds')
    return Counter(templates=int(buyer and w['phase']<2),buyer=int(buyer),
                   rank_after_open=int(n>2 and w['used_rank']),nodes=wk['nodes'],
                   pruned=wk['pruned'],assignments=wk['assignments'],stopped=wk['stopped'],
                   limited=wk['limited'],complete=wk['enumerated'],direct=wk['direct_frames'],
                   paid=s['fit_frames'],proxy=s['goal_frames'],menu=s['menu_frames'])


def exact_score(t,n,w,kept):
    word=t['x'][n]
    a.confirm(kept,w,h.model(**w['first']),word)
    bank={a.pool_key(m):m for m in kept}
    counts=Counter(h.play(word,m) for m in bank.values())
    entropy=sum((v/len(bank))*math.log(len(bank)/v) for v in counts.values())
    seen=Counter(j for w0 in t['x'][:n] for j in w0)
    novelty=sum((14-word.index(j))*.05/(1+seen[j]) for j in set(word))
    expected=entropy+1.35*sum(p*(1-p) for p in w['p'])+.16*novelty
    check(abs(expected-w['menu_best'])<1.e-10,'selected offer merit')


def outcome(kept,chosen,key,goal):
    true,sign=h.world(*key)
    classes=Counter(a.behavior(m) for m in kept)
    unique={a.behavior(m):m for m in kept}
    check(a.behavior(true) in unique,'truth retained')
    # Each unseen benchmark name permutation within an identical star preserves all jobs.
    mass={k:math.factorial(10)//math.prod(math.factorial(v) for v in Counter(k).values())
          for k in unique}
    y=h.evaluate(goal['x'],true)
    differences=[]
    for m in unique.values():
        split=h.witness(m,true)
        error=sum(p!=q for p,q in zip(h.evaluate(goal['x'],m),y,strict=True))
        check((split is None)==(a.behavior(m)==a.behavior(true)),'star invariant')
        differences.append(dict(group=classes[a.behavior(m)],orbit=mass[a.behavior(m)],
            witness=split,errors=error,chosen=a.behavior(m)==a.behavior(chosen)))
    return dict(behaviors=len(classes),fits=len(kept),details=differences,
                representative=a.medoid(kept,chosen),sha=r.digest(kept))


def trajectory(t,fitted,goal):
    x=t['x']
    y=[h.display(row,t['y'][0][0]) for row in t['y']]
    template=a.Template()
    kept=None
    stats=Counter()
    resolution=[]
    for n in range(2,33):
        if n in (16,32):
            row=fitted['atlas' if n==16 else 'atlas-cold']
            m=h.model(row['kind'],row['jobs'])
            w=row['work']
            stats.update(meter(t,n,w,template,m))
            if n==32:
                check(w['atlas']['enumerated'] and m in kept,'final completeness')
                a.confirm(kept,w,h.model(**w['first']))
                tail=outcome(kept,m,(t['g'],t['k']),goal)
                break
            check(not w['atlas']['enumerated'],'16 truncated on screen')
        work=t['log'][n]['work']
        stats.update(meter(t,n,work,template))
        if work['phase']==2:
            if kept is None:
                kept,bound=a.exhaustive(template,x[:n],y[:n])
            if work['atlas']['enumerated']:
                exact_score(t,n,work,kept)
                stats['offer_verified']+=1
            else:
                check(len(set(map(a.pool_key,kept)))>=work['fits'],'partial bank')
            resolution.append([n,len(kept),len(set(map(a.behavior,kept)))])
            kept=[v for v in kept if h.play(x[n],v)==y[n]]
        template.ingest(work['phase'],x[n],y[n])
    return dict(g=t['g'],work=stats,initial=bound,stages=resolution,final=tail)


def buyer(root,name,held):
    tapes,meta=r.tapes(root,name)
    tables={s:r.read(root,s+'-'+name) for s in ('base','checks','fit','atlas','mapped')}
    units,paths,totals={},[],Counter()
    prices=defaultdict(list)
    seen={}
    for key,t in tapes.items():
        check(all(v[key]['sha']==t['sha'] for v in tables.values()),'receipt')
        start,checks,old,fit,graded=[v[key]['arms'] for v in tables.values()]
        units[key]=dict(start=c.deploy(key,t,held[key],start['start'],checks['start'],'start')[0])
        check(set(fit)==set(graded)=={'atlas','direct','atlas-cold','direct-cold'},'coverage')
        applies=name=='atlas' and key[1]=='Fill'
        if applies:
            paths.append(trajectory(t,fit,held[key]))
        elif name=='atlas':
            meter(t,2,t['log'][2]['work'],a.Template())
            for n in range(3,32):
                w=t['log'][n]['work']
                check('atlas' not in w,'ordinary mode')
                search.calls(t,n,w,True)
            totals.update(first_offers=1,ordinary_calls=29)
        for n,suffix in ((16,''),(32,'-cold')):
            main,first=fit['atlas'+suffix],fit['direct'+suffix]
            r.same([first['work'],first['fit']],[main['work'],main['fit']],'shared search')
            r.same({k:first[k] for k in ('kind','jobs')},main['work']['first'],'first graph')
            check(('atlas' in main['work'])==applies,'schedule recognition')
            prices['fit'].append(main['fit'])
            for a1,a2 in [('atlas','rival'),('direct','first')]:
                tag=a1+suffix
                row=fit[tag]
                if not applies:
                    prior=old[a2+suffix]
                    check(row['raw']==prior['raw'],'identical contracted program')
                    totals['identity']+=1
                sig=r.digest([t['x'][:n],t['y'][:n],a1])
                check(seen.setdefault(sig,row['raw'])==row['raw'],'same prefix')
                c.charge(row)
                scores,_,_=c.deploy(key,t,held[key],row,graded[tag],tag)
                units[key][tag]=scores
                prices[tag].append(row['cost'])
                prices['grade'].extend(u['cost'] for u in graded[tag].values())
                totals.update(graphs=1,grades=len(scores),ineligible=sum(not s['passed'] for s in scores.values()))
    return dict(data=meta['sha'],checks={k:r.digest(list(d.values())) for k,d in tables.items()},
                work=totals,meters={k:r.timing(v) for k,v in prices.items()},paths=paths,
                units=r.digest(list(units.values())),results=c.group(units) if name=='atlas' else {})


def report(root,names):
    held,meta=r.cases(root)
    return dict(goals=meta['sha'],buyers={name:buyer(root,name,held) for name in names})


if __name__=='__main__':
    print(r.canonical(report(Path('reserve'),sys.argv[1:] or (*r.FIXED,'rival','mix','atlas'))).decode())
