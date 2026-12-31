"""Development effects for the full panel, keeping real ties and all misses."""
import gzip
from collections import defaultdict
from itertools import combinations
from math import fsum,ceil,log
from gauge.results import delta,totals,RAD,FAMILY
from .records import (FIRST,RULES,DESIGNS,read,canonical,digest,require,path,
                      commit_once,pack,eligible,total)
from . import fit,service


def save(stage,data):
    p=path(stage)
    if p.exists():
        require(gzip.decompress(p.read_bytes())==canonical(data),stage)
    else:
        commit_once(p,pack(data))


def summarize():
    work=defaultdict(list)
    rows=defaultdict(dict)
    storage=defaultdict(list)
    service_cpu=defaultdict(lambda:defaultdict(list))
    def add(name,i,m,n,z,t,v):
        g,k=i
        n=int(n)
        q=t['x'][:n],t['y'][:n]
        ok=t['ok'] and eligible(z.get('cumulative',total(v['cost'],z['fee'])))
        require(z['prefix']==digest(canonical(q)) and z['artifact']==v['sha']==digest(v['raw'].encode())
                and z['ok']==ok and z['q']==(z['hits']/14336 if ok else 0.)
                and int(z['mask'],16).bit_count()==z['hits'],'grade')
        key=name,k,str(n),m
        require(g not in rows[key],'duplicate')
        rows[key][g]=z
        work[name+'/head'].append(z['fee'])
        work[name+'/grade'].append(z['execution'])
    for name in DESIGNS:
        t,u=read('buy-'+name),read('check-'+name)
        for i,b in t.items():
            require(b['ok']==eligible(b['cost']) and b['moves']==1088 and
                    digest(canonical([b['x'],b['y']]))==b['sha']==u[i]['sha'] and
                    not u[i]['additional_moves'],'buyer')
            work[name+'/acquire'].append(b['cost'])
            work[name+'/replay'].append(u[i]['cost'])
        f=read('fit-'+name)
        scores=read('grade-fit-'+name)
        for i,b in t.items():
            s=scores[i]
            require(b['sha']==s['sha']==f[i]['sha'],'link')
            arms=f[i]['arms']
            roster={m+u for m in (fit.BASE+(('identity','challenge') if name=='active' else ())) for u in ('','-cold')}
            require(set(arms)==roster and set(s['extras'])=={'oracle'} and
                    set(s['arms'])==roster|{'oracle'},'roster')
            for m,v in (arms|s['extras']).items():
                work[name+'/'+m].append(v['cost'])
                n=32 if m.endswith('-cold') else 16
                if m!='oracle':
                    require(v['prefix']==digest(canonical([b['x'][:n],b['y'][:n]])),'fit timing')
                caps=s['arms'][m]
                require(set(caps)==({'32'} if n==32 else {'16','32'}),'deadline')
                for n,z in caps.items():
                    add(name,i,m,n,z,b,v)
                    if m.startswith('identity'):
                        other=s['arms'][m.replace('identity','challenge')][n]
                        require(z['prediction']==other['prediction'] and z['artifact']==other['artifact'],
                                'reconstruction')
            work[name+'/grader'].append(s['cost'])
    t=read('buy-active')
    f=read('service')
    for i,s in read('grade-service').items():
        require(set(s['arms'])==set(service.METHODS) and t[i]['sha']==f[i]['sha']==s['sha'],'service')
        for m,caps in s['arms'].items():
            prev=digest(b'{}')
            for n in sorted(caps,key=int):
                z=caps[n]
                v=f[i]['methods'][m][n]
                require(prev==v['pre'] and z['moves']==34*int(n),'state')
                prev=v['post']
                require(prev==digest(canonical(v['state'])) and len(canonical(v['state']))==v['storage'],'cache')
                storage[m].append(v['storage'])
                add('service',i,m,n,z,t[i],v)
                work['service/'+m+'/'+n].append(z['cumulative'])
                if n=='32':
                    service_cpu[i[1]][m].append(z['cumulative']['cpu'])
    quality=defaultdict(dict)
    units=defaultdict(dict)
    for (name,k,n,m),a in rows.items():
        first=FIRST
        require(sorted(a)==list(range(first,first+8)),'histories')
        key='/'.join([name,k,n])
        scores=[a[g]['q'] for g in sorted(a)]
        units[key][m]=scores
        extra=dict(tail=100*sum(w['tail'] for w in a.values())/(8*3584),
                   exact=100*sum(w['exact'] for w in a.values())/2048)
        quality[key][m]=dict(percent=100*fsum(scores)/8,met=sum(v>=.95 for v in scores),
            perfect=sum(v==1 for v in scores),floor=sum(v['floor'] for v in a.values()),
            failed=sum(not v['ok'] for v in a.values()),**extra)
    effects={}
    for key,d in units.items():
        for m,h in combinations(sorted(set(d)-{'oracle'}),2):
            effects[key+'/'+m+'/'+h]=delta(d[m],d[h])
    for k in RULES:
        for n in ('16','32'):
            for a,b in combinations(DESIGNS,2):
                x,y=(units['/'.join([j,k,n])] for j in (a,b))
                for m in sorted(set(x).intersection(y)-{'oracle'}):
                    effects['/'.join(['buyer',k,n,m,a,b])]=delta(x[m],y[m])
        for m,c in service_cpu[k].items():
            if m not in ('increment','final'):
                effects['cpu/'+k+'/'+m+'/increment']=delta([.8*min(1,x/5) for x in c],
                    [min(1,x/5) for x in service_cpu[k]['increment']])
    require(len(effects)<=FAMILY,'allocation')
    count={s:sum(len(v) for key,v in rows.items() if key[0]==s) for s in sorted({k[0] for k in rows})}
    return dict(quality=quality,units=units,counts=count,max_storage={k:max(v) for k,v in storage.items()},
                costs={k:totals(v) for k,v in work.items()},tests=len(effects),
                excludes_zero=sum(l>0 or u<0 for v,m,l,u in effects.values()),
                halfwidth=100*RAD,width_target=ceil(2*log(2*FAMILY/.05)*256)),effects


if __name__=='__main__':
    report,effects=summarize()
    save('scores',report)
    save('contrasts',effects)
    print({k:v for k,v in report.items() if k not in ('units','costs','quality')})
