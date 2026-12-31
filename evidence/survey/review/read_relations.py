"""Independent survey relation release, grading, reachable witnesses and held bounds."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
import numpy as np
import torch
if __package__:
    from . import survey_math as a, read_survey as u,waypoint_math as w,waypoint_forward as f
    from . import read_deploy as d,read_calibration as c,relative_math as r,read_waypoint as b
else:
    import survey_math as a,read_survey as u,waypoint_math as w,waypoint_forward as f
    import read_deploy as d,read_calibration as c,relative_math as r,read_waypoint as b


def recover(record,logs,source,x,y,directory):
    labels,unique,ids,_=f.assignments(logs,x,y,Counter())
    info=logs['net']['live']
    a.check(info['hash']==record['weight'],'history')
    pos=logs['choices']['live']
    a.check(pos==int(np.argmin(info['loss'])) and logs['candidates'][pos]['code']==source['code'],'choice')
    theta=f.weights(directory,record['g'],'live',record['weight'])
    frames=f.frames(unique,len(x))
    z=f.forward(theta,frames)
    f.check_forecast(info,frames,ids,z)
    values=c.anchors(frames,z)[ids[pos],0]
    a.check(np.array_equal(values>0,source['field']) and
            np.array_equal(np.where(abs(values)==31,np.sign(values),0),labels[pos]),'sites')
    return values



def demonstration(spec,rule,sites):
    # Give explicit words, padded after the relevant output. One may always
    # start at a chosen endpoint for Lag and Run on these short offsets.
    i,j,k=sites
    starts=[]
    for start,end in [(i,j),(j,k),(i,k)]:
        row=(end//24-start//24+12)%24-12
        col=(end%24-start%24+12)%24-12
        cmds=[1 if row>0 else 3]*abs(row)+[0 if col>0 else 2]*abs(col)
        a.check((rule=='lag' and 1<=len(cmds)<=2) or
                (rule=='run' and not row*col and 1<=len(cmds)<=12),'physical displacement')
        starts.append([start]+cmds)
    paths=[v+[0]*(13-len(v)) for v in starts]
    for p in paths:
        a.word(p,12)
    act,ref=w.refer(paths,spec['code'])
    idx=(np.arange(3),np.array([len(v)-2 for v in starts]))
    a.check(act[idx].tolist()==[j,k,k] and ref[idx].tolist()==[i,j,i],'operands')
    a.check(r.execute(r.template(spec),paths)[idx].tolist()==[2,1,1],'readings')
    return starts


def diagnose(t,goal,spec,triangles,tag,cache,stats,rows,examples):
    m=spec['code']
    rule=t['k'].lower()
    truth=np.abs(goal['y'])
    pair=w.refer(goal['x'],m)
    change=r.relations(spec)
    first=r.primary_triangle(change)
    a.check(first==triangles,'recorded triangle')
    selected=r.support(tuple(m))
    actual=r.support(w.TARGET[rule])
    seen=np.zeros_like(change)
    seen[pair]=True
    seen|=seen.T
    a.check(not (seen&~selected).any(),'reachable')
    layer=('cold' if tag else 'frozen')
    key=f"{t['k']}/{layer}"
    if first:
        stats['lookup_triangle']+=1
        i,j,k=first['sites']
        for label,allow in [('selected',selected),('target',actual)]:
            stats['first_possible_'+label]+=int(allow[i,j] and allow[i,k] and allow[j,k])
    common=actual&selected
    for name,allow in [('selected',selected),('target',actual),('both',common),('held',seen)]:
        sites=r.restricted_triangle(change,allow)
        if sites:
            stats['reachable_'+name]+=1
            i,j,k=sites
            a.check(change[i,j] and not change[i,k] and not change[j,k],'odd parity')
            if name=='both' and tuple(m)==w.TARGET[rule] and key not in examples:
                examples[key]=dict(g=t['g'],sites=sites,changes=[1,0,0],prefixes=demonstration(spec,rule,sites))
    direct=cache['direct']
    max_hits=r.held_upper(pair,spec,truth)
    hits=int((direct==truth).sum())
    a.check(hits==int((r.predict(pair,spec)==truth).sum())<=max_hits,'integer bound')
    for arm,z in cache.items():
        if arm!='point':
            a.check((z==truth).sum()<=max_hits,'comparison family maximum')
    point=cache['point']
    fixed=int(((direct==truth)&(point!=truth)).sum())
    lost=int(((direct!=truth)&(point==truth)).sum())
    a.check(fixed-lost==hits-int((point==truth).sum()),'paired effect')
    out=rows[key]
    out['upper'].append(max_hits)
    out['point_delta'].append(fixed-lost)
    out['invalid_source_triangle'].append(int(first is not None and not all(
        actual[i,j] for i,j in zip(first['sites'],first['sites'][1:]+first['sites'][:1],strict=True))))
    out['held_odd'].append(int(r.restricted_triangle(change,seen) is not None))
    out['fixed'].append(fixed)
    out['lost'].append(lost)
    out['odd'].append(int(r.restricted_triangle(change,common) is not None))
    for arm,z in cache.items():
        out[arm].append(int(np.count_nonzero(z==truth)))


def receipt(t,goal,old,stage,grades,record,directory,stats,rows,examples,bills,summaries):
    a.check(a.sha([t['x'],t['y']])==t['sha']==old['sha']==stage['sha']==grades['sha'],'history')
    a.check(t['prices']=={str(n):a.fees(n) for n in (16,32)},'order ledger')
    truth,sign=a.source(t['g'],t['k'])
    names={m+tag for tag in ('','-cold') for m in r.METHODS}
    a.check(names==set(stage['arms'])==set(grades['arms']),'arms')
    a.check(set(stage['log'])=={'16','32'},'logs')
    runs={}
    witnesses=set()
    for n,tag in [(16,''),(32,'-cold')]:
        x,y=t['x'][:n],t['y'][:n]
        prior=old['arms']['live'+tag]
        source=prior['spec']
        structural=source['kind']=='program'
        previous=old['log'][str(n)]
        log=stage['log'][str(n)]
        a.check(a.sha([x,y])==previous['prefix']==log['prefix'],'prefix')
        a.check(w.encode(source)==prior['raw'].encode() and
                a.sha(prior['raw'].encode())==log['parent']==prior['sha'],'source bytes')
        a.check(prior['cost']==log['original'] and len(log['extra'])==int(structural),'cost linkage')
        bills['extra'].extend(log['extra'])
        fresh={'point':w.simulate(source,goal['x'])}
        if structural:
            values=recover(record,previous,source,x,y,directory)
            direct=r.specification('direct',record,source['code'],values)
            witnesses.add(str(n))
        for kind in r.METHODS:
            name=kind+tag
            arm=stage['arms'][name]
            spec=r.specification(kind,record,source['code'],values) if structural else source
            graph,fields=r.artifact(spec)
            a.check(all(a.canonical(arm[q])==a.canonical(v) for q,v in fields.items()),'payload')
            a.check(b.total(prior['cost'],*log['extra'],arm['emission'])==arm['cost'],'deployment fee')
            ok=u.cost(arm['cost'],5) and u.cost(t['cost'],10)
            bills['relation-emit'].append(arm['emission'])
            bills['standalone-relation'].append(arm['cost'])
            stats['eligible']+=int(ok)
            stats['programs']+=1
            h=arm['sha']
            if h not in runs:
                train=r.execute(graph,t['x'])
                z=r.execute(graph,goal['x'])
                for out,paths in ((train,t['x']),(z,goal['x'])):
                    predicted=(r.predict(w.refer(paths,spec['code']),spec) if structural else a.predict(spec,paths))
                    a.check(np.array_equal(out,predicted),'position comparison')
                runs[h]=(train,z)
            tr,z=runs[h]
            fresh[kind]=z
            a.check(np.array_equal(tr[:n]*sign,y),'paid responses')
            match=(tuple(spec['code'])==w.TARGET.get(truth['kind']) if structural
                   else truth['kind']==spec['kind'])
            caps=(16,32) if not tag else (32,)
            a.check(set(grades['arms'][name])==set(map(str,caps)),'deadlines')
            for cap in caps:
                actual=grades['arms'][name][str(cap)]
                u.cost(actual['cost'])
                bills['relation-head'].append(actual['cost'])
                q=d.metric(tr[:cap],z,t['y'][:cap],np.asarray(goal['y']),ok)
                expected=dict(q,artifact=h,cost=actual['cost'],wrong=None,law=match)
                a.check(a.canonical(actual)==a.canonical(expected) and q['head']==sign,'grade')
                summaries[t['k'],str(cap),name].append(expected)
                stats['readouts']+=1
        for name in ('sham','restore'):
            src=runs[stage['arms']['direct'+tag]['sha']]
            other=runs[stage['arms'][name+tag]['sha']]
            a.check(all(np.array_equal(v,z) for v,z in zip(src,other,strict=True)),'intervention behavior')
        a.check(stage['arms']['direct'+tag]['raw']==stage['arms']['restore'+tag]['raw'],'exact restore')
        if structural:
            diagnose(t,goal,direct,grades['triangles'][str(n)],tag,fresh,stats,rows,examples)
            stats['structural']+=1
    a.check(set(grades['execution'])==set(runs) and witnesses==set(grades['triangles']),'coverage')
    for cost in grades['execution'].values():
        u.cost(cost)
        bills['relation-execute'].append(cost)


def charges(values):
    return dict(n=len(values),cpu=math.fsum(v['cpu'] for v in values),wall=math.fsum(v['wall'] for v in values),
                peak=max(v['kib'] for v in values),maximum=max(v['cpu'] for v in values))


def review(root,buyer,goals,parameters,directory,report):
    t=u.archive(root,'tapes-'+buyer)
    past=u.archive(root,'learn-'+buyer)
    fits=u.archive(root,'relation-'+buyer)
    grades=u.archive(root,'grade-relation-'+buyer)
    stats=Counter()
    rows=defaultdict(lambda:defaultdict(list))
    bills=defaultdict(list)
    examples={}
    summaries=defaultdict(list)
    for tape,g,old,stage,score in zip(t,goals,past,fits,grades,strict=True):
        group=tape['g']-452400
        receipt(tape,g,old,stage,score,parameters[group],directory,stats,rows,examples,bills,summaries)
    for (law,n,m),items in summaries.items():
        fields=('ok','hits','iid','persistence','whole','inverse','paid_wrong','head_floor','law')
        expected={k:sum(it[k] for it in items) for k in fields}
        expected.update(group_hits=[v['hits'] for v in items],wrong=[None]*8,service=sum(v['q']>=.95 for v in items))
        a.check(expected==report['summary']['/'.join((buyer,law,n,m))],'group summary')
    cost={key:charges(v) for key,v in bills.items()}
    for k,v in cost.items():
        if k!='extra':
            a.check(v==report['bills'][buyer][k],'reported bill')
    return dict(stats=stats,examples=examples,rows=rows,bills=cost,fits=a.sha(fits),grades=a.sha(grades))


def run(root,directory):
    cal=c.calibration(root)
    goals=u.read_goals(root)
    report=json.loads(gzip.decompress((root/'relations.json.gz').read_bytes()))
    buyers={q:review(root,q,goals,cal,directory,report) for q in u.BUYERS}
    checked=0
    for buyer,k,n,left,right,gaps,diff,lo,hi in report['contrasts']:
        if all(name.removesuffix('-cold') not in r.METHODS for name in (left,right)):
            continue
        lhs,rhs=[report['summary']['/'.join((buyer,k,n,m))]['group_hits'] for m in (left,right)]
        delta=[x-y for x,y in zip(lhs,rhs,strict=True)]
        mean=sum(delta)/(8*3072)
        width=math.sqrt(math.log(4e6)/4)
        a.check(delta==gaps and [100*mean,max(-1,mean-width)*100,min(1,mean+width)*100]==[diff,lo,hi],
                'contrasts')
        checked+=1
    return dict(buyers=buyers,contrasts=checked)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--weights',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(a.canonical(run(args.root,args.weights)).decode())
