"""Pair within installations. The same groups recur across schedules and deadlines."""
import gzip,json
from collections import defaultdict
from itertools import combinations
from math import fsum,ceil,log
from gauge.results import delta,totals,RAD,FAMILY
from .records import (FIRST,RULES,DESIGNS,read,digest,canonical,require,eligible,total,pack,
                      path,commit_once)
from . import service

STAGES=('base','challenge','proposal','condition','joint')
LIVE=('proposal.learned','proposal.learned-paid','condition.local','joint.learned')
EXTRA=(('proposal.learned-fixed','proposal.ratio'),('proposal.fixed-learned','proposal.ratio'),
       ('proposal.learned-fixed','proposal.fixed-learned'),('condition.local-paid','condition.full-paid'))
GROUPS=list(range(FIRST,FIRST+8))


def analyze():
    seals={}
    costs=defaultdict(list)
    data=defaultdict(dict)
    misses=0
    costs_per_unit=[]
    def load(name):
        seals[name]=digest(path(name).read_bytes())
        return read(name)
    for b in DESIGNS:
        tapes=load('buy-'+b)
        for r in tapes.values():
            require(r['moves']==160 and r['fields']==768 and r['replies']==256 and
                    r['resets']==32 and r['ok']==eligible(r['cost']) and
                    r['sha']==digest(canonical([r['x'],r['y']])),'payer')
            costs['buyer'].append(r['cost'])
            costs['replay'].append(r['replay'])
        for stage in STAGES+(('flow',) if b=='breadth' else ()):
            f=load(stage+'-'+b)
            grades=load('grade-'+stage+'-'+b)
            for i,z in grades.items():
                t,r=tapes[i],f[i]
                g,k=i
                require(t['sha']==z['sha']==r['sha'],'same buyer')
                costs[stage+'/grade'].append(z['cost'])
                require(set(z['arms'])==set(r['arms'])|set(z['extras']),'missing arm')
                for m,v in (r['arms']|z['extras']).items():
                    price=stage+('/oracle' if m=='oracle' else '/fit')
                    costs[price].append(v['cost'])
                    q=z['arms'][m]
                    require(set(q)==({'32'} if m.endswith('-cold') else {'16','32'}),'deadlines')
                    for n,score in q.items():
                        size=int(n)
                        fee=total(v['cost'],score['fee'])
                        ok=t['ok'] and eligible(fee)
                        require(v['sha']==score['artifact']==digest(v['raw'].encode()) and ok==score['ok']
                                and score['q']==(sum(score['strata'])/1536 if ok else 0.)
                                and score['prefix']==digest(canonical([t['x'][:size],t['y'][:size]])),
                                'deployment')
                        costs_per_unit.append(fee)
                        misses+=not ok
                        data[b,k,n,stage+'.'+m][g]=score
        del grades,f
    money=defaultdict(dict)
    for (g,k),v in load('service').items():
        costs['final'].append(v['final'])
        costs['init'].append(v['init'])
        for n,decisions in v['steps'].items():
            for m,r in decisions.items():
                score=r['result']
                if m in service.METHODS[:3]:
                    require(score['prediction']==decisions['fresh']['result']['prediction'],'service')
                misses+=not score['ok']
                data['service',k,n,m][g]=score
                if n=='32':
                    costs['service/'+m].append(r['cumulative'])
                    money[k,m][g]=r['cumulative']['cpu']
    units=defaultdict(dict)
    table=defaultdict(dict)
    means=defaultdict(list)
    count=0
    for (b,k,n,m),scores in data.items():
        require(sorted(scores)==GROUPS,'all groups')
        key='/'.join([b,k,n])
        a=[scores[g]['q'] for g in GROUPS]
        count+=len(a)
        units[key][m]=a
        table[key][m]=dict(percent=100*fsum(a)/8,perfect=a.count(1.),
            strata=[100*fsum(r['strata'][j] if r['ok'] else 0 for r in scores.values())/(8*768)
                    for j in range(2)])
        if b!='service':
            means[k,n,m].append(a)
    for (k,n,m),rows in means.items():
        if len(rows)==len(DESIGNS):
            units['schedule-mean/'+k+'/'+n][m]=[fsum(h)/len(h) for h in zip(*rows,strict=True)]
    effects={}
    for key,d in units.items():
        def add(a,b):
            effects[key+'/'+a+'/'+b]=delta(d[a],d[b])
        if key.startswith('service/'):
            for a,b in combinations(sorted(d),2):
                add(a,b)
            continue
        for a in LIVE:
            for b in sorted(d):
                if a!=b and not any(m in b for m in ('.identity','.oracle')):
                    add(a,b)
        for a,b in EXTRA:
            add(a,b)
    for k in RULES:
        for n in ('16','32'):
            for a,b in combinations(DESIGNS,2):
                x,y=(units['/'.join((j,k,n))] for j in (a,b))
                for m in sorted(set(x)&set(y)):
                    if '.identity' not in m and '.oracle' not in m:
                        effects['/'.join(('purchase',k,n,m,a,b))]=delta(x[m],y[m])
        for b in service.METHODS[:-1]:
            effects['/'.join(('cpu',k,b,'warm'))]=delta(
                [.8*min(1,money[k,b][g]/20) for g in GROUPS],
                [min(1,money[k,'warm'][g]/20) for g in GROUPS])
    require(len(effects)<=FAMILY,'allocation')
    return dict(files=seals,units=units,table=table,grades=count,misses=misses,
                costs={n:totals(c)for n,c in costs.items()},peak=totals(costs_per_unit),
                comparisons=len(effects),excludes_zero=sum(l>0 or u<0 for v,m,l,u in effects.values()),
                radius=100*RAD,groups_needed=ceil(2*log(2*FAMILY/.05)*18**2)),effects


if __name__=='__main__':
    a,e=analyze()
    for name,x in [('scores',a),('contrasts',e)]:
        if path(name).exists():
            require(gzip.decompress(path(name).read_bytes())==canonical(x),'reproduction')
        else:
            commit_once(path(name),pack(x))
    print({k:v for k,v in a.items() if k not in ('files','units','table','costs')})
