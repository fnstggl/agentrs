"""Aggregate claims, transmitter clock scope and conditional pairing arithmetic."""
from collections import Counter
from math import ceil,comb,log,sqrt
from statistics import mean
import json
from aliases.review.reference import check,canonical,sha
if __package__:
    from . import diagnostic_check as c
else:
    import diagnostic_check as c


def timing(items):
    return dict(cpu=sum(q['cpu'] for q in items),wall=sum(q['wall'] for q in items),
                peak_kib=max(q['kib'] for q in items),max_cpu=max(q['cpu'] for q in items))


def run():
    raw=(c.ROOT/'diagnosis.json').read_bytes()
    report=json.loads(raw)
    sources={}
    count=0
    stats={}
    for stage in ('late','recipient'):
        transfer=stage=='recipient'
        fit,records=c.h.read(stage,'tests')
        outcome,grades=c.h.read('grade-'+stage,'tests')
        sources[stage+'-tests.json.gz']=fit
        sources['grade-'+stage+'-tests.json.gz']=outcome
        rows=report[stage]
        check(set(rows['laws'])==set(c.h.MECHANISMS),'all laws')
        work=dict(buy=timing([r['cost'] for r in records]),grade=timing([q['cost'] for q in grades]))
        names=set(grades[0]['rows'])
        count+=comb(len(names),2)*len(c.h.MECHANISMS)
        if transfer:
            work.update(solver=timing([t['cost'] for r in records for t in r['fits'].values()]),
                        transmitter=timing([r['send'] for r in records]),
                        messages=sum(r['bytes'] for r in records),
                        actions=sum(c.tariff(r['tape']['x'])['actions'] for r in records))
            stats['opposite_clock']=timing([r['mislead'] for r in records])
        else:
            work.update(solver=timing([r['solver'] for r in records]),
                        actions={tag:sum(r['tapes'][tag]['bill']['actions'] for r in records)
                                 for tag in records[0]['tapes']})
        check(work==rows['work'],'reported work')
        for k in c.h.MECHANISMS:
            trials=[z for z in records if z['k']==k]
            observed=[z for z in grades if z['k']==k]
            table={}
            for arm in names:
                items=[q['rows'][arm] for q in observed]
                by_group=[1-q['ss']/4608 if q['eligible'] else 0 for q in items]
                table[arm]=dict(quality=mean(by_group),by_group=by_group,hits=sum(q['hits'] for q in items),
                     failures=sum(not q['eligible'] for q in items))
                if transfer:
                    sample=[u['fits'][arm]['record'] for u in trials]
                    table[arm].update(packet=[z['packet'] for z in sample],use=[z['weight'] for z in sample])
            check(table==rows['laws'][k]['table'],'all scores')
            if transfer:
                delta={arm:100*(value['quality']-table['none']['quality']) for arm,value in table.items()}
                check(delta==rows['laws'][k]['transfer_points'],'point gains')
                if k in c.CHANGED:
                    stats[k]=dict(intact=delta['intact'],misleading=delta['misleading'])
                    check(all(q['fits']['misleading']['record']==q['fits']['wrong']['record']
                              for q in trials),'opposite label sends same byte as flip')
            else:
                y=[q['tapes']['actual']['y'] for q in trials]
                first=[next((i+1 for i in range(24,32) if w[i]!=w[0]),None) for w in y]
                effects={a:sum(u['rows']['actual']['pred']!=u['rows'][a]['pred'] for u in observed)
                         for a in ('muted','changed','fresh','frozen')}
                check(first==rows['laws'][k]['first'] and effects==rows['laws'][k]['last_effect'],
                      'late contrasts')
    radius=sqrt(log(40*count)/2)
    check(sources==report['sources'] and count==report['comparisons']==530 and
          report['clusters']==4 and report['radius']==radius and
          report['minimum_for_radius_02']==ceil(radius**2*4/.02**2),'paired family')
    stats['pooled']={k:mean(stats[l][k] for l in c.CHANGED) for k in ('intact','misleading')}
    for mode in [*c.CHANGED,'pooled']:
        item=stats[mode]
        plus,minus=item['intact'],item['misleading']
        item['equiprobable_points']=(plus+minus)/2
        item['break_even_match']=-minus/(plus-minus)
    return dict(source=sha(raw),schedules=stats,comparisons=count,radius=radius)


if __name__=='__main__':
    print(canonical(run()).decode())
