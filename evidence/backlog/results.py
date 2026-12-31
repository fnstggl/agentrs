"""Full-group quality contrasts for all planned comparisons. No promotion path."""
from collections import defaultdict
from itertools import combinations
from math import fsum,ceil,log
import gzip
from gauge.results import delta,totals,RAD,FAMILY
from .records import (read,canonical,commit_once,pack,digest,require,path,DESIGNS,
                      FIRST,RULES)


def results():
    scores=defaultdict(dict)
    costs=defaultdict(list)
    seals={}
    misses=0
    inputs=0
    def data(name,offset=0):
        seals[name]=digest(path(name).read_bytes())
        return read(name,FIRST+offset)
    def add(label,m,g,r):
        nonlocal misses,inputs
        require(r['q']==(1-r['ae']/98304 if r['ok'] else 0),'fee')
        require(g not in scores[label,m],'duplicate')
        scores[label,m][g]=r['q']
        misses+=not r['ok']
        inputs+=1
    for buyer in DESIGNS:
        for stage in ('base','scale','challenge','learned','surgery','rebind','mix','direct','send'):
            if stage=='direct' and buyer!='repeat':
                continue
            offset=1000 if stage=='send' else 0
            label=stage+'-'+buyer
            fit=data(label,offset)
            for (g,k),r in data('grade-'+label,offset).items():
                a=fit[g,k]
                require(a['sha']==r['sha'],'grade')
                costs[stage+'/grader'].append(r['cost'])
                for m,measures in r['arms'].items():
                    v=(a['arms']|r.get('extras',{}))[m]
                    costs[stage+'/fit'].append(v['cost'])
                    for n,row in measures.items():
                        require(row['artifact']==v['sha'] and sum(bytes.fromhex(row['error']))==row['ae'],'errors')
                        kind='recipient' if offset else 'deployment'
                        add('/'.join([kind,buyer,k,n]),stage+'.'+m,g,row)
        timing=data('service-'+buyer)
        for i,d in data('grade-service-'+buyer).items():
            g,k=i
            require(d['sha']==timing[i]['sha'],'service')
            costs['service/judge'].append(d['cost'])
            for mode,methods in d['work'].items():
                for method,values in methods.items():
                    costs['service/'+mode+'/'+method].append(timing[i]['work'][mode][method]['32']['cumulative'])
                    for n,row in values.items():
                        add('/'.join(['service',mode,buyer,k,n]),method,g,row)
            for n,row in d['first'].items():
                add('first/'+buyer+'/'+k,n,g,row)
            add('first/'+buyer+'/'+k,'start',g,d['start'])
    for label in ('reopen-late','pooled-late','reopen-neutral'):
        fitted=data(label,2000)
        for i,v in data('grade-'+label,2000).items():
            g,k=i
            require(v['sha']==fitted[i]['sha'],'late')
            costs[label+'/grade'].append(v['cost'])
            for m,t in v['arms'].items():
                costs[label+'/fit'].append(fitted[i]['arms'][m]['cost'])
                for n,r in t.items():
                    add('late/'+k+'/'+n,label+'.'+m,g,r)
    for name,offset in [('onset',2000),('late',2000),('neutral',2000),('recipient',1000)]+[(b,0) for b in DESIGNS]:
        for v in data('buy-'+name,offset).values():
            costs['purchase/'+name].append(v.get('incremental',v['cost']))
    units=defaultdict(dict)
    for (key,m),d in scores.items():
        require(len(d)==8 and set(g%8 for g in d)==set(range(8)),'complete')
        units[key][m]=[d[g] for g in sorted(d)]
    effects={}
    def record(key,x,y):
        require(key not in effects,'unique')
        effects[key]=delta(x,y)
    for key,rows in units.items():
        if key.startswith('deployment/'):
            active=['mix.live','learned.live','rebind.live']
        elif key.startswith('late/'):
            active=['reopen-late.open-cold']
        elif key.startswith('recipient/'):
            active=['send.intact','send.empty']
        else:
            active=['live']
        for m in active:
            if m not in rows:
                continue
            for other in sorted(rows):
                if (other!=m and not other.startswith(('base.oracle','send.known'))
                        and '.identity' not in other):
                    record(key+'/'+m+'/'+other,rows[m],rows[other])
        if 'surgery.cut' in rows:
            for p in ('surgery.sham','base.library'):
                record(key+'/'+p+'/cut',rows[p],rows['surgery.cut'])
    for k in RULES:
        for n in ('16','32'):
            for a,b in combinations(DESIGNS,2):
                x,y=[units['deployment/'+j+'/'+k+'/'+n] for j in (a,b)]
                for m in sorted(set(x)&set(y)):
                    if m!='base.oracle' and '.identity' not in m:
                        record('/'.join(['buyer',k,n,m,a,b]),x[m],y[m])
    require(len(effects)<=FAMILY,'allocation')
    return dict(archive=seals,units=units,measurements=inputs,misses=misses,
           tests=len(effects),excludes_zero=sum(l>0 or u<0 for d,m,l,u in effects.values()),
           halfwidth=100*RAD,groups_needed=ceil(2*log(2*FAMILY/.05)*32**2),
           costs={k:totals(v)for k,v in costs.items()}),effects


if __name__=='__main__':
    report,contrasts=results()
    for name,v in [('scores',report),('contrasts',contrasts)]:
        if path(name).exists():
            require(gzip.decompress(path(name).read_bytes())==canonical(v),'changed report')
        else:
            commit_once(path(name),pack(v))
    print({k:v for k,v in report.items()if k not in ('units','costs','archive')})
