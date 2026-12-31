"""Aggregate entire groups, retaining costs, paired differences and immutable archive links."""
import math
import sys
from .records import (FIRST,DESIGNS,RULES,digest,path,read,total,require,canonical)


def meter(costs):
    return dict(total(*costs),n=len(costs),slowest=max(c['cpu'] for c in costs))


def summarize(stage,name):
    seals={}
    def collect(s):
        label=s+'-'+name
        seals[label]=digest(path(label).read_bytes())
        return read(label)
    x=collect(stage)
    if stage in ('buy','check','frontier','refront'):
        c=meter([v['cost'] for v in x.values()])
        return dict(files=seals,cost=c,moves=sum(v.get('moves',0)for v in x.values()))
    z=collect('grade-'+stage)
    rival=collect('grade-challenge') if stage!='challenge' else z
    head=[]
    outcomes={}
    for arm in z[FIRST,'Hold']['arms']:
        for n in ('16','32'):
            if arm.endswith('-cold') and n=='16':
                continue
            entry={}
            for k in RULES:
                u=[(g,k) for g in range(FIRST,FIRST+8)]
                rows=[z[i]['arms'][arm][n] for i in u]
                for i,item in zip(u,rows):
                    a=x[i]['arms'].get(arm,z[i]['extras'].get(arm))
                    require(x[i]['sha']==z[i]['sha']==rival[i]['sha'] and
                            a['sha']==item['artifact'] and
                            item['q']==(1-item['ae']/98304 if item['ok'] else 0),'pair')
                delta=[r['q']-rival[i]['arms']['rival' if n=='16' else 'rival-cold'][n]['q']
                       for i,r in zip(u,rows)]
                head.extend(v['fee'] for v in rows)
                entry[k]=dict(q=sum(r['q'] for r in rows)/8,
                              paired_rival=delta,mean_delta=sum(delta)/8,
                              solved=sum(r['q']>=.95 for r in rows),
                              missed=sum(not r['ok'] for r in rows),
                              level=sum(r['hits'] for r in rows)/(8*6144),
                              tail=sum(r['tail'] for r in rows)/(8*1536*16),
                              exact=sum(r['ae']==0 and r['ok'] for r in rows))
            outcomes[arm+'/'+n]=entry
    cost=meter([v['cost'] for r in x.values() for v in r['arms'].values()])
    return dict(files=seals,proposals=cost,grading=meter([v['cost'] for v in z.values()]),
                included_heads=meter(head),outcomes=outcomes)


def table(stages):
    return dict(histories=8,comparison_limit=50000,
                radius=math.sqrt(2*math.log(2*50000/.05)/8),
                schedules={s:{d:summarize(s,d) for d in DESIGNS} for s in stages})


if __name__=='__main__':
    print(canonical(table(sys.argv[1:])).decode())
