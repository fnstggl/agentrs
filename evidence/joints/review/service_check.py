"""Independent deadline, payload, score and operational comparison on fixed histories."""
from collections import Counter
from itertools import product,permutations
from pathlib import Path
from math import fsum,sqrt,log
import gzip
import json
import sys
if __package__:
    from . import late_math as a
else:
    import late_math as a
s,h,require=a.s,a.h,a.require
MODES=('live','reset','counts','cache','batch')
CALLS={'multi':(4,8,16,32),'final':(32,)}
M=a.m.M


def payload(method,x,y):
    # Native fields are float64 prior and state, int32 counters and
    # byte-per-Boolean clean vectors. The order itself is compact JSON.
    require(method in MODES,'service')
    total=8*M+len(s.canonical([x,y]))
    if method in ('counts','live','cache'):
        total+=8*M
    if method=='live':
        total+=8*18*M
    memo=set(map(tuple,x)) if method=='cache' else set()
    total+=sum(len(w)+M for w in memo)
    return total,len(memo)


def call(item,score,name,x,y,choice,goal,valid):
    require(item['prefix']==s.sha([x,y]) and item['index']==choice['index'],'program choice')
    size,entries=payload(name,x,y)
    wire=len(s.canonical([item['raw'],item['head']]))
    require(size==item['retained_bytes'] and entries==item['cache_entries']
            and wire==item['response_bytes'],'payload')
    z,c=a.graph(item,x+goal['x'],choice['index'])
    n=len(x)
    require(score['hash']==item['hash'] and score['z']==z[n:] and score['within'] is valid,
            'deployment')
    head=s.head(z[:n],y)
    q,long,_=s.quality(head,z[n:],goal['truth'])
    if not valid:
        q=long=0
    drift=max(abs(float(q)-score['q']),abs(float(long)-score['long']))
    head_drift=max(abs(float(u)-v) for u,v in zip(head,item['head'],strict=True))
    require(max(drift,head_drift)<1e-12,'score or head')
    return dict(q=float(q),long=float(long),bytes=wire,retained=size,entries=entries),c,head_drift,drift


def case(input_row,prior,logged,grade,goal,earlier):
    x,y=h.check_tape(input_row)
    g,k=input_row['g'],input_row['k']
    require(input_row['sha']==logged['sha']==grade['sha']==earlier['sha'],'purchase source')
    require(goal['digest']==s.sha(goal['x']) and goal['truth']==s.site(g,k).prices(goal['x']),
            'goal source')
    j=s.LAWS.index(k)
    require(logged['order']==list(MODES[j:]+MODES[:j]) and
            logged['schedules']==(['final','multi'] if g%2 else ['multi','final']),
            'rotation')
    require(set(logged['tests'])==set(grade['tests'])==set(CALLS),'service schedules')
    winners={n:a.choose(prior,a.exposure(x[:n],y[:n]),y[:n])[0] for n in CALLS['multi']}
    reference=logged['tests']['multi']['live']['decisions']
    for n in ('16','32'):
        require(reference[n]['raw']==earlier['arms']['live'][n]['raw'],'original live graph')
    measured={}
    differences=Counter()
    peak=Counter()
    errors=Counter()
    for schedule,limits in CALLS.items():
        runs=logged['tests'][schedule]
        assessments=grade['tests'][schedule]
        require(set(runs)==set(assessments)==set(MODES),'method grid')
        for method,run in runs.items():
            valid=h.eligible(run['cost'])
            require(valid is run['within'],'deadline charge')
            results=run['decisions']
            require(set(results)==set(assessments[method])==set(map(str,limits)),'response deadlines')
            sizes=[]
            for n in limits:
                tag=str(n)
                record=results[tag]
                check=assessments[method][tag]
                read,usage,head_err,score_err=call(record,check,method,x[:n],y[:n],winners[n],goal,valid)
                measured[schedule,method,n]=read
                peak|=Counter(usage)
                errors['head']=max(errors['head'],head_err)
                errors['score']=max(errors['score'],score_err)
                sizes.append(read['retained'])
                base=reference[tag]
                differences['graph']+=int(record['raw']!=base['raw'])
                differences['head']+=int(record['head']!=base['head'])
                same=grade['tests']['multi']['live'][tag]
                differences['bits']+=sum(u!=v for u,v in zip(check['z'],same['z'],strict=True))
            require(max(sizes)==run['payload'],'peak retained')
    return measured,differences,peak,errors


def charges(folder,training,tapes):
    raw=json.loads(gzip.decompress((folder/'practice.json.gz').read_bytes()))
    require(len(training)==len(raw)==8,'practice')
    bills=Counter()
    paid=Counter()
    for i,(p,t) in enumerate(zip(raw,training)):
        require(p['h']==t['h']==i and t['source']==s.sha(p),'training ledger')
        bill={k:v*len(p['y']) for k,v in s.tariff(p['x']).items()}
        require(bill==p['bill'],'practice cost')
        bills.update(bill)
    for (g,k),r in tapes.items():
        require(r['practice']==s.sha(training[g-s.GROUPS.start]) and r['within'],'acquisition input')
        paid.update(r['bill']['32'])
    setup=json.loads((folder/'service-setup.json').read_bytes())
    require(len(setup)==1,'service setup')
    info=setup[0]['detail']
    require(info['structures']==M and info['proposals']==s.sha(a.lineage.WORLD)
            and info['ends']==a.lineage.ENDS and info['groups']==a.lineage.SHAPES
            and info['integration']==2048 and info['digest']==s.sha(a.m.pol.words(418866,2048,True))
            and info['setup_bytes']==M*(89*2+2049*8)
            and info['lookup_bytes']==sum(20*8*(n+1)**3 for n in CALLS['multi']),'table sizes')
    buyer=json.loads((folder/'tapes-seeker-setup.json').read_bytes())
    records=dict(practice=h.timing(z['cost'] for z in raw),
            training=h.timing(z['cost'] for z in training),purchase=h.timing(z['cost'] for z in tapes.values()),
            buyer_setup=h.timing(z['cost'] for z in buyer))
    return dict(tariffs=dict(practice=bills,actual=paid),upstream=records,
        acquisition_training_cpu=fsum(v['cpu'] for v in records.values()),
        table_bytes=info['lookup_bytes']+info['setup_bytes'],service_setup=setup[0]['cost'])


def paired(group_values,lo,hi,r):
    require(len(group_values)==8 and all(lo<=v<=hi for v in group_values),'group bounds')
    delta=fsum(group_values)/8
    half=(hi-lo)*r
    return [delta,max(lo,delta-half),min(hi,delta+half)]


def aggregate(schedule,methods,all_grades,judgement,upstream,rad):
    ticks=CALLS[schedule]
    initial=upstream['service_setup']['cpu']
    output={}
    averages={}
    # Pair by group across the five correlated installations.
    for name in MODES:
        views=[r['tests'][schedule][name] for r in methods.values()]
        cpu=h.timing(t['cost'] for t in views)
        verification=h.timing(z['cost'] for r in judgement.values()
                   for z in r['tests'][schedule][name].values())
        av={}
        for g in s.GROUPS:
            av[g,'cpu']=fsum(min(10.,methods[g,k]['tests'][schedule][name]['cost']['cpu'])
                             for k in s.LAWS)/len(s.LAWS)
            for n in ticks:
                av[g,n]=fsum(all_grades[g,k][schedule,name,n]['q'] for k in s.LAWS)/len(s.LAWS)
        averages[name]=av
        summary={}
        for n in ticks:
            items=[d[schedule,name,n] for d in all_grades.values()]
            summary[str(n)]=dict(mean=fsum(t['q'] for t in items)/40,
                 long=fsum(t['long'] for t in items)/40,
                 response_bytes=sum(t['bytes'] for t in items),
                 retained_peak=max(t['retained'] for t in items),
                 cache_entries=sum(t['entries'] for t in items))
        total=initial+cpu['cpu']
        output[name]=dict(clocks=cpu,misses=sum(not t['within'] for t in views),
                  judge=verification,service_cpu=total,
                  with_training_and_orders_cpu=total+upstream['acquisition_training_cpu'],
                  with_judge_cpu=total+upstream['acquisition_training_cpu']+verification['cpu'],
                  group_seconds=[av[g,'cpu'] for g in s.GROUPS],deadlines=summary)
    contrasts=[]
    for left,right in permutations(MODES,2):
        for key in (*ticks,'cpu','margin'):
            which='cpu' if key=='margin' else key
            factor=.9 if key=='margin' else 1.
            differences=[averages[left][g,which]-factor*averages[right][g,which] for g in s.GROUPS]
            scale=10. if which=='cpu' else 1.
            contrasts.append([left,right,key,*paired(differences,-scale*factor,scale,rad)])
    fastest=min(MODES[1:],key=lambda mode:output[mode]['service_cpu'])
    return dict(methods=output,comparisons=len(contrasts),digest=s.sha(contrasts),
            live=[r for r in contrasts if r[0]=='live'],best_rival=fastest,
            full_range=sum(r[-2]==(-9 if r[2]=='margin' else (-10 if r[2]=='cpu' else -1))
                          and r[-1]==(10 if r[2] in ('cpu','margin') else 1) for r in contrasts),
            ratio=output['live']['service_cpu']/output[fastest]['service_cpu'])


def review(folder):
    ft=lambda stem:h.read(folder,stem)
    items,grades,tapes,goals,learned=map(ft,('service','service-grade','tapes-seeker','goals','learned-seeker'))
    training=json.loads((folder/'learning.json').read_bytes())
    source=charges(folder,training,tapes)
    values={}
    drift=Counter()
    errors=Counter()
    limit=Counter()
    for key,t in tapes.items():
        pr=a.profile(training[key[0]-s.GROUPS.start])
        v,d,c,e=case(t,pr,items[key],grades[key],goals[key],learned[key])
        values[key]=v
        drift.update(d)
        limit|=c
        errors|=e
    calls=sum(map(len,values.values()))
    comps=len(MODES)*(len(MODES)-1)*sum(len(ticks)+2 for ticks in CALLS.values())
    radius=sqrt(log(40*comps)/(2*len(s.GROUPS)))
    tables={schedule:aggregate(schedule,items,values,grades,source,radius) for schedule in CALLS}
    require(sum(b['comparisons'] for b in tables.values())==comps,'pairing')
    return dict(digests=[s.sha(list(q.values())) for q in (items,grades,tapes,goals,learned)],
           stages=calls,forecasts=calls*256,peak=limit,disagreements=drift,max_error=errors,
           source=source,adjusted=comps,unit_radius=radius,tables=tables)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical(review(folder)).decode())
