"""Independent reader of the large-graph proposal supply, selection and grades."""
import json
from pathlib import Path
import sys
from collections import Counter,defaultdict
import numpy as np
import torch
from rollup.review import rollup_check as r,rollup_math as m
from rollup.seeded import fit as native
if __package__:
    from . import writer_path as path
else:
    import writer_path as path

same,sha,read,check=r.same,r.sha,r.read,m.check
MODES=('direct','hybrid')
MEASURES=('last','hits','complete','loss')
FILES=('lab/compose_log.py','lab/induce.py','rollup/writer.py','rollup/writer.md',
       'rollup/seeded.cpp','rollup/seeded.py','aggregate/train.py','work/route.py')
MERGES={sum(a+3*(a-j) for j in range(0,a,3)) for a in range(1,289)}
PRIOR=r.ROOT/'rollup'/'review'


def setup(root,snapshots=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    r.keys(root,r.BUYERS)
    report=read(PRIOR/'train_check.json')
    models=path.models(root if snapshots is None else snapshots,report)
    ids={a:report['runs'][mode]['checkpoints'][str(20*n)] for a,(mode,n) in path.WEIGHTS.items()}
    specs={}
    for b in r.BUYERS:
        sources=read(root/b/'key')|{p:sha((r.ROOT/p).read_bytes()) for p in FILES}
        spec=dict(buyer=b,files=sources,models=ids)
        same(read(root/'writer'/b/'key'),spec,'writer source binding')
        specs[b]=sha(spec)
    return specs,models


def timing(bills,times):
    generation=('schedule','features','score','sample_assemble','select')
    check(set(bills)==set(path.ARMS) and set(times)==set(path.ARMS)|{'verify','peak_kib'},'arm bills')
    r.charges({k:times[k] for k in ('verify','peak_kib')},['verify'],True)
    for a,v in bills.items():
        r.charges(v,(*generation,'generate','native','check','compile'))
        for j in range(2):
            check(sum(v[k][j] for k in generation)<=v['generate'][j]+1e-6,'generator bracket')
        q=times[a]
        check(set(q)=={'coverage',*MODES},'grade bill')
        r.charges({'coverage':q['coverage']},['coverage'])
        for k in MODES:
            r.charges(q[k],['reload','apply','fit16','fit32','grade16','grade32'])


def provenance(x,y,bank,p,seeds,raw):
    # Restore displaced categories before using the baseline counter checks.
    normalized={k:v for k,v in bank.items() if k not in ('provenance','injected')}
    n=bank['restarts']
    attempts=path.COUNT*n
    same(bank['injected'],attempts,'slot substitutions')
    for name in ('merged','random'):
        normalized[name]+=attempts//2
    r.survivors(normalized,x,y)
    extra=bank['merged']-1452*n
    check((n and extra in MERGES) or (not n and not extra),'pre-injection merges')
    check(n+bank['rounds']<=bank['retained']<=52*(n+bank['rounds']),'population bounds')
    first={}
    for i,t in enumerate(seeds):
        first.setdefault(sha(t),i)
    unique=list(first.values())
    src=bank['provenance']
    admitted,late,archive=(src[k] for k in ('admitted_by_restart','last_by_restart','archive_indices'))
    for group in (admitted,late):
        check(len(group)==n,'restart list')
        for row in group:
            same(row,sorted(set(row)&set(unique)),'membership by first syntax')
            check(len(row)<=52 and len({raw[i].tobytes() for i in row})==len(row),'population diversity')
    if bank['evaluations']-bank['enumerated']<=350000:
        for before,after in zip(admitted,late,strict=True):
            check(set(after)<=set(before),'cached disappearance')
    same(archive,sorted(set(archive)&set(unique)) if n else [],'archive first indices')
    ix=[first.get(sha(t)) for t in bank['survivors']]
    for i,c,s in zip(ix,bank['costs'],bank['signs'],strict=True):
        if i is not None:
            check(i in archive,'survivor archive')
            same([c,s],[p['costs'][i],p['signs'][i]],'survivor identity')
    total=sum(map(len,admitted))
    alive=sorted(set(i for row in admitted for i in row))
    exact=[i for i in unique if n and p['costs'][i]==0]
    best=p['winner'] if n else None
    same(src,dict(offered=96,tokens=1440,unique=len(unique),attempts=attempts,
                  evaluations=n*len(unique),duplicates=attempts-n*len(unique),rejected=0,
                  costs=p['costs'] if n else [None]*96,signs=p['signs'] if n else [None]*96,
                  best_index=best,best_cost=p['costs'][best] if n else None,
                  preexisting=0,new_scored=n*len(unique),pruned=n*len(unique)-total,
                  admitted=total,admitted_unique=len(alive),admitted_by_restart=admitted,
                  last_by_restart=late,exact=exact,exact_admitted=[i for i in alive if i in exact],
                  archive_indices=archive,survivor_indices=ix,winner_index=ix[0],final_is_seed=ix[0] is not None),
         'supplied costs and literal syntax provenance')
    return Counter(offered=96,unique=len(unique),injected=attempts,original_scores=n*len(unique),
                   skipped=int(n==0),admitted=total,distinct_admitted=len(alive),last_members=sum(map(len,late)),
                   archived=len(archive),shortlisted=sum(i is not None for i in ix),returned=int(ix[0] is not None),
                   native_attempts=bank['attempts'],native_evaluations=bank['evaluations'],node_rows=bank['node_rows'])


def digest(z):
    arr=np.asarray(z)
    check(np.max(abs(arr))<=189,'signed range')
    return sha(arr.astype('<i2').tobytes())


def verify_arm(a,record,grade,case,model,rescore):
    x,y=case.x[:16],case.y[:16]
    check(set(record)=={'proposal','seeds','bank',*MODES},'arm keys')
    p=record['proposal']
    seeds,stats=path.replay(x,y,a,p['choices'],model if rescore else None)
    same(record['seeds'],seeds,'proposal syntax')
    raw=np.stack([m.arithmetic(t,x) for t in seeds])
    plus,minus=(np.abs(raw-s*y).sum((1,2)) for s in (1,-1))
    costs=np.minimum(plus,minus)
    signs=np.where(plus<=minus,1,-1)
    w=int(costs.argmin())
    same(p,dict(choices=p['choices'],trees=sha(seeds),unique=len(set(map(sha,seeds))),
                costs=costs.tolist(),signs=signs.tolist(),winner=w),'paid ranking and sign')
    bank=record['bank']
    stats.update(provenance(x,y,bank,p,seeds,raw))
    if rescore:
        tree,replica=native(x,y,seeds)
        same([tree,replica],[bank['survivors'][0],bank],'sample native replay')
        stats.update(native_replays=1)
    # Direct coverage is measured at the locked sign, before any later fit.
    z=signs[:,None,None]*np.stack([m.arithmetic(t,case.test) for t in seeds])
    d=abs(z-case.truth)
    coverage=dict(hits=(d==0).sum((1,2)).tolist(),last=(d[:,:,-1]==0).sum(1).tolist(),
                  complete=(d==0).all(2).sum(1).tolist(),loss=d.sum((1,2)).tolist(),answers=digest(z))
    stats.update(arms=1,replayed_arms=int('replayed_slates' in stats),ties=int((costs==costs[w]).sum()>1),
                 sign_ties=int((plus==minus).sum()),paid_exact=int(costs[w]==0),paid_loss=int(costs[w]),
                 best_last=max(coverage['last']),best_complete=max(coverage['complete']),
                 any_last=int(max(coverage['last'])==len(case.test)),any_full=int(not min(coverage['loss'])))
    for which,tree in zip(MODES,(seeds[w],bank['survivors'][0]),strict=True):
        same(record[which],case.execute(tree)[0],which+' graph and metadata')
        scores=case.both(tree)
        stats.update(graphs=1,grades=2)
        for cap,score in scores.items():
            score['answers']=digest(score['answers'])
            stats.update({which+'_'+cap+'_'+q:score[q] for q in MEASURES})
        if which=='direct':
            same([coverage[q][w] for q in MEASURES]+[digest(z[w])],
                 [scores['16'][q] for q in MEASURES]+[scores['16']['answers']],'direct choice vs VM')
        else:
            same(min(scores['16']['fit']),bank['costs'][0],'native winner vs VM')
        coverage[which]=scores
    same(grade,coverage,'coverage, grade and answer digests')
    return stats


def paths(root,b,g,k):
    label=f'{g}-{k}.json'
    out=root/'writer'/b
    return root/b/label,out/label,out/f'{g}-{k}-grade.json'


def verify(root,b,g,k,specs,models):
    tape_f,lock_f,grade_f=paths(root,b,g,k)
    tape=read(tape_f)[0]
    doc,bills=read(lock_f)
    judged,times=read(grade_f)
    timing(bills,times)
    case=r.Case(g,k,b,tape)
    for cap in (16,32):
        prefix=sha([tape['x'][:cap],tape['y'][:cap]])
        same(tape['locks'][str(cap)]['prefix'],prefix,'prefix lock')
        if cap==16:
            same(doc['prefix'],prefix,'writer prefix')
    same(doc['spec'],specs[b],'writer spec')
    same(judged['lock'],sha(doc),'commit before grades')
    check(set(doc)=={'arms','spec','prefix'} and set(judged)=={'arms','lock'},'lock structure')
    check(set(doc['arms'])==set(judged['arms'])==set(path.ARMS),'arm set')
    sample=(b,g,k) in path.SAMPLE
    rows={a:verify_arm(a,doc['arms'][a],judged['arms'][a],case,models.get(a),sample) for a in path.ARMS}
    return dict(buyer=b,group=g,kind=k,record=[sha(doc),sha(judged)],prefix=prefix,rows=rows)


def invariance(root,records):
    """Audit sign-invariant proposals and dominance of the best archived rank."""
    forecasts={}
    out=Counter()
    for b,g,k in panel():
        f,h,_=paths(root,b,g,k)
        doc=read(h)[0]
        same(sha(doc),records[f'{b}/{g}-{k}.json'][0],'reopened writer lock')
        tape=read(f)[0]
        x,y=np.array(tape['x'][:16]),np.array(tape['y'][:16])
        canonical=min(sha([x.tolist(),(sign*y).tolist()]) for sign in (1,-1))
        for a,row in doc['arms'].items():
            p=row['proposal']
            # Every feature treats a simultaneous target inversion symmetrically.
            # The zero baseline ignores the observed data entirely.
            tag=(a,canonical if a!='flat' else None)
            payload={k:p[k] for k in ('trees','unique','choices')}
            if a!='flat':
                payload.update(costs=p['costs'],winner=p['winner'])
            fingerprint=sha(payload)
            if tag in forecasts:
                same(forecasts[tag],fingerprint,'writer invariance')
                out['repeat_'+a]+=1
            forecasts[tag]=fingerprint
            bank=row['bank']
            if not bank['restarts']:
                continue
            cost=bank['costs'][0]
            check(cost<=min(p['costs']),'lost lower cost in archive')
            out['rank_comparisons']+=len(p['costs'])
            if cost==min(p['costs']):
                best=row['hybrid']['tree']
                columns,num=m.shape(best)
                misses=np.count_nonzero(bank['signs'][0]*m.arithmetic(best,x)!=y)
                prior=len(columns)==7 and len(set(columns))==6 and num==2 and not m.stacked(best)
                priority=(int(best!=0) if type(best) is int else (2 if prior else 3))
                for j,value in enumerate(p['costs']):
                    if value==cost:
                        missed=np.count_nonzero(p['signs'][j]*m.arithmetic(row['seeds'][j],x)!=y)
                        check((misses,priority,2*len(columns)-1+num)<=(missed,2,15),'lost tie rank')
                        out['tie_rank_comparisons']+=1
    return out


def panel():
    return ((b,g,k) for b in r.BUYERS for g in range(16) for k in m.KINDS)


def finalize(root,results):
    records,full,detail={},{},{}
    totals=Counter()
    summary=defaultdict(Counter)
    policy=defaultdict(Counter)
    for q in results:
        b,g,k=q['buyer'],q['group'],q['kind']
        key=f'{b}/{g}-{k}.json'
        check(key not in records,'duplicate panel member')
        records[key]=q['record']
        full[key]=q['prefix']
        detail[key]=q['rows']
        check(set(q['rows'])==set(path.ARMS),'panel arms')
        changed=k in ('branch','path')
        for a,c in q['rows'].items():
            totals.update(c)
            summary[b+'/'+k+'/'+a].update(c)
            if changed:
                policy[a].update(c)
    check(set(records)=={f'{b}/{g}-{k}.json' for b,g,k in panel()},'panel completeness')
    earlier=read(PRIOR/'rollup_check.json')['measurements_sha256']
    same(sha(full),earlier,'previously reviewed paid records')
    same([totals[k] for k in ('arms','graphs','grades','offered','slates','replayed_arms','native_replays')],
         [1920,3840,7680,184320,1474560,534,72],'work scope')
    fields=('arms','paid_exact','any_full','any_last','best_last','best_complete',
            'direct_16_last','direct_32_last','hybrid_16_last','hybrid_32_last',
            'distinct_admitted','shortlisted','returned')
    return dict(rows=fields,
                groups={slot:[values[k] for k in fields] for slot,values in summary.items()},
                changed=dict(policy),totals=totals,measurement_sha256=earlier,
                forecast_rank_checks=invariance(root,records),
                records_sha256=sha(records),checks_sha256=sha(detail),
                sample=sorted(path.SAMPLE))


def run(root,snapshots=None):
    ctx=setup(root,snapshots)
    return finalize(root,(verify(root,b,g,k,*ctx) for b,g,k in panel()))


if __name__=='__main__':
    data=Path(sys.argv[1]) if len(sys.argv)>1 else r.ROOT/'rollup/.cache'
    weights=Path(sys.argv[2]) if len(sys.argv)>2 else data
    print(json.dumps(run(data,weights),sort_keys=True,separators=(',',':')))
