"""Request-by-request service accounting, cache reconstruction and grading."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from pulses import star as search
if __package__:
    from . import check_star as s,check_reading as r,check_traces as t
else:
    import check_star as s,check_reading as r,check_traces as t

check=t.check
POLICIES=['fresh','matrix','grid','one','single']
TIMES=(4,8,16,32)
OVERWRITE=('starts','start_duplicates','judged','generated','unique_projections',
           'judged_repeats','analysis_predictions','unselected_coordinate_trials',
           'uncollapsed_cells')
GRID=('commission_cells','kept_cells','discarded_cells')


def timing(costs):
    d=t.clock(costs)
    d['peak_kib']=d.pop('peak')
    return d


def replay(x,y,kind):
    # One exact source search for each distinct prefix, using a new
    # counter each time. Supply the independent polynomial matrices.
    stats=Counter(family_scale_profiles=13000)
    if kind=='static':
        k,v=search.static(x,y,stats)
        state={'mode':b'static'}
        i,loss=s.inv.static(x,s.orient(y))
        check(v==i[int(loss.argmin())],'static preference')
    else:
        k=kind
        F=s.forms(x,k)
        grid=s.opening(s.orient(y),F)
        state={'mode':k.encode(),'rows':F.astype('<f8').tobytes(),
               'grid':grid.astype('<f8').tobytes()}
        params=search.conditional(F,s.orient(y),stats)
        v=search.optimize(F,s.orient(y),k,params,stats)
        s.validate_counts(stats,len(x))
    return k,v,state,stats


def grade(k,v,x,y,goals,target,n):
    raw=r.build(dict(kind=k,v=v))
    values,_=r.execute(raw,x+goals)
    check(values==r.channels(dict(kind=k,v=v),x+goals),'VM')
    # Reproduce the serialized binary64 forecast, then separately
    # check the fit and every hit with exact rational arithmetic.
    data=np.array(values[:n])/1024
    obs=np.array(y[:n])
    z=data-data.mean()
    slope=(z@(obs-obs.mean())+(1 if y[0]>=0 else -1))/(z@z+1)
    head=[float(obs.mean()-slope*data.mean()),float(slope)]
    p=head[0]+np.asarray(values[32:])*(head[1]/1024)
    e=np.abs(p-target)
    sig=t.sha(raw)
    q=dict(sha=sig,head=head,values=values[:n]+values[32:],pred=p.tolist(),
           absolute=float(sum(e)),hits=int(np.count_nonzero(e<=.75)))
    diffs=r.assess(q,sig,values,y[:n],target)
    info=dict(kind=k,v=v,head=head,sha=sig,bytes=len(raw),input=t.sha([x[:n],y[:n]]))
    return info,t.sha(q),q['hits'],diffs


def ledger(calls,policy):
    trips=[]
    costs=[]
    saved=[]
    carry=0
    for n,(record,data,stat) in calls.items():
        if policy in ('one','single') and n!=32:
            continue
        bill=Counter({k:v for k,v in stat.items() if type(v) is int})
        state={}
        if policy in ('matrix','grid','single'):
            state={k:b for k,b in data.items() if k!='grid' or policy!='matrix'}
        if carry and state:
            bill['family_scale_profiles']=0
            if 'rows' in state:
                bill['restored_rows']=carry
            if 'grid' in state:
                for k in GRID:
                    bill[k]=0
                bill['restored_grids']=1
        size=sum(map(len,state.values()))
        saved.append(dict(**record,state={k:t.sha(b) for k,b in state.items()},stored=size))
        trips.append(str(n))
        costs.append(bill)
        carry=n
    corrected=sum(costs,Counter())
    archived=corrected.copy()
    if 'judged' in corrected:
        for k in OVERWRITE:
            archived[k]=costs[-1][k]
        archived['unselected_coordinate_trials']=65*costs[-1]['coordinate_steps']-corrected['accepted_moves']
    return dict(zip(trips,saved)),corrected,archived


def review(folder):
    ids=['tapes','star','requests','grade-requests']
    tapes,models,requests,grades=[t.archive(folder,z,'star') for z in ids]
    source={k:t.sha((folder/f'{k}-star.json.gz').read_bytes()) for k in ids}
    ref=json.loads((folder/'cache_results.json').read_bytes())
    check(ref['inputs']==source and ref['learned_retention']=='NOT_TESTED','sources')
    raw={k:Counter() for k in POLICIES}
    corrected={k:Counter() for k in POLICIES}
    diffs=[]
    prefixes={k:Counter() for k in TIMES}
    stamps=[]
    for i,(row,fit,svc,g) in enumerate(zip(tapes,models,requests,grades,strict=True)):
        x,y=t.evidence(row,'star')
        kind=s.commission(y,row['data']['work'])
        _,goals,target=r.targets(row['g'],row['k'])
        j=i%5
        check(svc['order']==POLICIES[j:]+POLICIES[:j] and
              set(svc['schedules'])==set(g['grade'])==set(POLICIES),'service coverage')
        calls={}
        rewards={}
        for n in TIMES:
            k,v,cache,bill=replay(x[:n],y[:n],kind)
            if n>=16:
                ori=fit['caps'][str(n)]
                orig=ori['models']['star']
                check((k,v)==(orig['kind'],orig['v']),'locked deployment')
                s.validate(bill,ori['bill'])
            rec,digest,hits,delta=grade(k,v,x,y,goals,target,n)
            diffs.append(delta)
            calls[n]=(rec,cache,bill)
            rewards[str(n)]=(hits,digest)
            counts={q:v for q,v in bill.items() if type(v) is int}
            prefixes[n].update(counts)
            stamps.append([i,n,counts])
        for p,a in svc['schedules'].items():
            ok=t.allowed(row['cost']) and t.allowed(a['cost'],15 if p in ('one','single') else 60)
            records,true,observed=ledger(calls,p)
            check(records==a['records'] and a['eligible'] is ok,'state or decision')
            check(a['counts']['selected_family']==kind and
                  a['counts']['opening_log_margins']==row['data']['work']['opening_log_margins'],
                  'commissioning')
            for key in ('display','effective_cells','prior_risk','projected_risk','truncated'):
                check(a['counts'].get(key)==calls[32][2].get(key),'last diagnostic')
            seen=Counter({k:z for k,z in a['counts'].items() if type(z) is int})
            check(seen==observed,'original mixed work')
            corrected[p].update(true)
            raw[p].update(seen)
            check(g['grade'][p]=={q:dict(hits=rewards[q][0],digest=rewards[q][1],
                 credit=rewards[q][0] if ok else 0) for q in records},'service grade')
        t.allowed(g['cost'],float('inf'))
    check(timing([q['cost'] for q in grades])==ref['grade'],'grade timings')
    summary={}
    for p in POLICIES:
        ns=(32,) if p in ('one','single') else TIMES
        rows=[z['schedules'][p] for z in requests]
        times=[a['cost'] for a in rows]
        sizes=[e['stored'] for a in rows for e in a['records'].values()]
        by={k:[[g['grade'][p][str(n)]['credit'] for g in grades if g['k']==k] for n in ns]
            for k in t.LAWS}
        hits=[sum(sum(a[j]) for a in by.values()) for j in range(len(ns))]
        totals=timing(times)
        record=dict(**totals,by_group=by,total_grade=hits,calls=len(sizes),max_bytes=max(sizes),
                    bytes=sum(sizes),forfeits=sum(not a['eligible'] for a in rows),
                    cpu_by_group=[sum(z['cpu'] for z in times[i:i+5]) for i in range(0,40,5)])
        check(record==ref['report'][p],'service summary')
        summary[p]={k:v for k,v in record.items() if k not in ('by_group','cpu_by_group')}
    a=np.array(diffs)
    return dict(inputs=source,per_request=t.sha(stamps),source_replays=len(stamps),
                corrected=corrected,uncached_by_prefix=prefixes,overwritten=OVERWRITE,
                original={p:{k:c[k] for k in OVERWRITE} for p,c in raw.items()},
                summary=summary,max_head=float(a[:,0].max()),max_pred=float(a[:,1].max()),
                min_margin=float(a[:,2].min()))


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(t.canonical(review(root)).decode())
