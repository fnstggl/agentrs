"""Read back delayed disclosure with held, replayed and fresh counterfactuals."""
import argparse
from collections import Counter
import math
from pathlib import Path
if __package__:
    from . import secondary_math as u
else:
    import secondary_math as u
np,c,check=u.np,u.c,u.check

# Filtration for the proposal generator. Final signs always use actual readings.
PLAN={'frozen':(16,None,'actual'),'held':(24,'frozen','actual'),'open':(32,'held','actual'),
      'fresh':(32,None,'actual'),'long':(32,None,'actual'),
      'replay':(32,'held','replay'),'neutral':(32,'held','neutral')}


def orders(g,k):
    rng=u.rng(814000+g)
    def sparse(n):
        ids=np.argpartition(rng.random((n,8,30)),1,axis=2)[:,:,:2]
        return np.sum(np.left_shift(1,ids),axis=2).tolist()
    x=c.OPEN+sparse(22)
    extra=rng.integers(c.FULL+1,size=(8,8)).tolist()
    extra[0][0]=c.FULL
    branches={}
    for key,q in [('actual',extra),('replay',x[2:10]),('neutral',sparse(8))]:
        branches[key]=dict(x=q,y=c.actual(g,k,q).tolist(),moves=26*len(q))
    y=c.actual(g,k,x).tolist()
    return dict(x=x,y=y,branches=branches,moves=26*len(x)+sum(t['moves'] for t in branches.values()))


def verify_twins(through,stage):
    check(through['x']==stage['x'] and through['y']==stage['y'],'common measurements')
    for name in ('replay','neutral'):
        check(through['branches'][name]==stage['branches'][name],'counterfactual equality')
    a,b=[r['branches']['actual'] for r in (through,stage)]
    check(a['x']==b['x'] and a['x'][0][0]==c.FULL and a['y'][0][0]!=b['y'][0][0],
          'first divergence at order 25')
    for name in ('frozen','held','replay','neutral'):
        for key in ('raw','spec','old','prefix','group','work'):
            check(through['arms'][name][key]==stage['arms'][name][key],('branch isolation',name,key))


def prior_offer(group,previous):
    mode=group['mode']
    if previous is None:
        return 'fresh'
    m,p=previous
    if m!=mode:
        return 'conflict'
    if not m:
        return 'single'
    count=group['work']['restarts']
    if p in group['offers'][:count]:
        return 'duplicate'
    check(group['offers'][count:]==[p],'missing old candidate')
    return 'kept'


def evidence(raw,arm,key,previous,prior,stats):
    n,parent,branch=PLAN[key]
    suffix=raw['branches'][branch]
    x=(raw['x']+suffix['x'])[:n]
    y=(raw['y']+suffix['y'])[:n]
    check(arm['prefix']==c.sha([x,y]),'decision prefix')
    group=arm['group']
    status=prior_offer(group,previous)
    check(status==arm['old'],'old candidate')
    u.inspect_bank(group,x,y,stats,kind='long' if key=='long' else 'block',added=status=='kept')
    spec,details=u.pick(group,x,y,prior,center=key=='long')
    check(details==arm['work'] and spec==arm['spec'],'ranking')
    check(arm['cost']==(arm['build'] if key=='long' else c.total(arm['build'],raw['load'])),'cost basis')
    if key=='open':
        base=raw['arms']['fresh']['group']
        for field,original in base.items():
            values=group[field]
            if status=='kept' and field in ('offers','errors'):
                values=values[:-1]
            check(values==original,('matched fresh proposals',field))
    return status


def verify(raw,gr,prior,stats):
    g,k=raw['g'],raw['k']
    trace=orders(g,k)
    check(all(trace[key]==raw[key] for key in trace) and
          c.sha(trace)==raw['sha']==gr['sha'],'prefixes and purchases')
    check(raw['ok']==c.eligible(raw['cost']) and raw['ok'] and
          set(raw['arms'])==set(gr['arms'])==set(PLAN),'availability')
    target=trace['branches']['actual']
    tape=dict(x=trace['x']+target['x'],y=trace['y']+target['y'],ok=raw['ok'])
    goals=c.goals(g)
    reference,polarity=c.draw(g,k)
    actual=c.feature(reference,goals)^polarity
    reports={}
    cache={}
    for key,(n,parent,branch) in PLAN.items():
        obj=raw['arms'][key]
        old=None if parent is None else raw['arms'][parent]['spec']
        state=evidence(raw,obj,key,old,prior,stats)
        prediction,held=u.run_vm(obj,tape['x'],goals,stats,cache)
        miss=int((prediction[24:]!=(np.asarray(target['y'])^polarity)).sum())
        cumulative=[obj['cost']]
        if parent:
            cumulative.insert(0,raw['arms']['frozen']['build'])
            if parent=='held':
                cumulative.insert(1,raw['arms']['held']['build'])
        report=dict(timing=obj['spec'][0],previous=state,
                    kept_selected=state=='kept' and obj['spec']==old,
                    fiterr=obj['work']['error'],later_misses=miss)
        if key=='open':
            report['differs_fresh']=obj['raw']!=raw['arms']['fresh']['raw']
        grades=gr['arms'][key]
        check(set(grades)==({'16','32'} if key=='frozen' else {'32'}),'releases')
        for d,mark in grades.items():
            cost=c.total(*cumulative,mark['fee'])
            check(c.eligible(cost)==mark['ok'],'cumulative budget')
            stats['max_cpu']=max(stats['max_cpu'],cost['cpu'])
            stats['peak_kib']=max(stats['peak_kib'],cost['kib'])
            priced=dict(obj,cost=c.total(*cumulative))
            hits=u.grade(tape,priced,int(d),mark,prediction,held,actual,stats)
            report[d]=dict(hits=hits,head=mark['head'])
        stats['programs']+=1
        reports[key]=report
    stats['moves']+=trace['moves']
    stats['orders']+=trace['moves']//26
    return dict(g=g,k=k,arms=reports)


def aggregate(rows):
    out={}
    for k in c.LAWS:
        units=[r['arms'] for r in rows if r['k']==k]
        records={}
        for key in PLAN:
            family=[r[key] for r in units]
            change=[r['open']['32']['hits']-r[key]['32']['hits'] for r in units]
            records[key]=dict(previous=Counter(r['previous'] for r in family),
                selected_old=sum(r['kept_selected'] for r in family),
                timing=Counter(str(r['timing']) for r in family),
                paid_miss=sum(r['fiterr'] for r in family),
                late_errors_under_true_sign=sum(r['later_misses'] for r in family),
                hits=sum(r['32']['hits'] for r in family),
                open_minus_arm=change)
        out[k]=dict(first=sum(r['frozen']['16']['hits'] for r in units),
                    differences=sum(r['open']['differs_fresh'] for r in units),
                    details=records)
    return out


def report(root):
    prior=u.weights(root)
    tapes=u.read(root,'late',692400)
    grades=u.read(root,'grade-late',692400)
    for a,b in zip(tapes[3::5],tapes[4::5],strict=True):
        verify_twins(a,b)
    stats=Counter()
    units=[verify(t,gr,prior[t['g']-200],stats) for t,gr in zip(tapes,grades,strict=True)]
    return dict(stats=stats,by_law=aggregate(units),seal=c.sha(units),
                acquisition_cpu=math.fsum(z['cost']['cpu'] for z in tapes))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('conduit'))
    print(c.dump(report(parser.parse_args().root)).decode())
