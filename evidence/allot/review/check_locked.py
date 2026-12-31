"""Replay each archived allocation program at its prescribed calibration caps."""
from collections import Counter
from pathlib import Path
import sys
if __package__:
    from . import check_orders as v
else:
    import check_orders as v

check=v.check
STAGES={'16':('16',16),'frozen':('16',32),'cold':('32',32)}


def valid(k,w):
    ok=(type(w) is list and len(w)==2 and all(type(u) is list and len(u)==8 and
        all(type(x) is int and -64<=x<=64 for x in u) for u in w))
    if not ok:
        return False
    if k in v.LAWS[:2]:
        return w==v.LOW
    if k=='Binding':
        return all(u[0]==0 and u.count(0)==7 and u.count(1)==1 for u in w)
    return k in v.LAWS[3:]


def verify(tape,fit,grade,buyer,names):
    x,y=v.evidence(tape,buyer)
    g,k=tape['g'],tape['k']
    w=v.goals(g)
    s=v.site(g,k)
    truth=v.count(k,s['v'],w)
    target=v.clean(s,truth)
    can=v.allowed(tape['cost'],30)
    v.allowed(grade['cost'],float('inf'))
    check(set(fit['caps'])=={'16','32'} and set(grade['caps'])==set(STAGES),'stages')
    checked=Counter()
    worst=0.
    edge=1.
    signals={}
    reports={name:[] for name in names}
    for cap in ('16','32'):
        record=fit['caps'][cap]
        n=int(cap)
        check(record['sha']==v.sha([x[:n],y[:n]]) and set(record['models'])==names,'prefix')
        ok=can and v.allowed(record['cost'],15)
        checked.update(fits=1)
        for name,m in record['models'].items():
            law,weights=m['kind'],m['v']
            check(valid(law,weights),'structural prior')
            key=(law,v.canonical(weights))
            if key not in signals:
                signals[key]=v.graph(law,weights,x+w)
            sig,values,meter=signals[key]
            check(m['sha']==sig and m['bytes']==meter['bytes'],'artifact')
            checked.update(emissions=1,bytes=meter['bytes'])
            for label,(freeze,budget) in STAGES.items():
                if freeze!=cap:
                    continue
                check(set(grade['caps'][label])==names,'graded arms')
                r=grade['caps'][label][name]
                check(r['eligible'] is ok and r['credit']==(r['hits'] if ok else 0),'eligibility')
                if label=='frozen':
                    check(r['sha']==grade['caps']['16'][name]['sha'],'frozen')
                diff,margin=v.grade(r,sig,values,y[:budget],target)
                edge=min(edge,margin)
                worst=max(worst,diff)
                checked.update(deployments=1,goals=len(w),refit=budget,over=int(not ok))
                reports[name].append((r['credit'],r['absolute'],sum(a==b for a,b in zip(values[32:],truth))))
    checked.update(loaded=len(signals),terminals=160*len(signals))
    return reports,checked,worst,edge


def collect(records):
    groups=list(zip(*records))
    hits,absolute,exact=zip(*[(sum(z[0] for z in g),sum(z[1] for z in g),sum(z[2] for z in g)) for g in groups])
    def first(j):
        steps=[16 if r[0][0]>=104 else 32 if r[j][0]>=104 else None for r in records]
        return dict(first=steps,censored=steps.count(None),capped=sum(q or 32 for q in steps)/8)
    return dict(hits=hits,absolute=[round(t,9) for t in absolute],exact_counts=exact,
                groups=[[z[0] for z in row] for row in records],frozen=first(1),cold=first(2))


def audit(folder,arm,buyer):
    archives=[v.archive(folder,key,buyer) for key in ('tapes',arm,'grade-'+arm)]
    names={'base','static','single','random','tempered','center','protected'} if arm=='search' else {arm}
    checks=Counter()
    worst=0.
    edge=1.
    totals={k:{z:[] for z in names} for k in v.LAWS}
    clocks={k:[] for k in ('16','32','grade')}
    for tape,fit,grade in zip(*archives,strict=True):
        rows,meter,err,margin=verify(tape,fit,grade,buyer,names)
        checks.update(meter)
        edge=min(edge,margin)
        worst=max(worst,err)
        for m,r in rows.items():
            totals[tape['k']][m].append(r)
        for cap,z in fit['caps'].items():
            clocks[cap].append(z['cost'])
        clocks['grade'].append(grade['cost'])
    return dict(sources=[v.sha(z) for z in archives],checks=checks,max_difference=worst,
                min_margin=edge,clocks={k:v.clocks(z) for k,z in clocks.items()},
                summary={k:{m:collect(z) for m,z in d.items()} for k,d in totals.items()})


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    pairs=sys.argv[2:] or ['search-blind','search-blocks','search-challenge','paired-blocks','challenge-challenge']
    print(v.canonical({z:audit(folder,*z.split('-')) for z in pairs}).decode())
