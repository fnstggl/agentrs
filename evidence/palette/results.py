"""Paired development contrasts. Never exclude a failed fit or a real tie."""
from collections import defaultdict
from itertools import combinations
from math import fsum,ceil,log
import gzip
from . import host,port,fit,rivals,service
from .records import read,require,digest,canonical,commit_once,pack,path,eligible,total,DESIGNS,RULES,FIRST
from gauge.results import delta,totals,RAD


def save(stage,data):
    p=path(stage)
    if p.exists():
        require(gzip.decompress(p.read_bytes())==canonical(data),stage)
    else:
        commit_once(p,pack(data))


def summarize():
    work=defaultdict(list)
    rows=defaultdict(dict)
    regions={}
    for g in range(FIRST,FIRST+8):
        x=host.goals(g)
        regions[g]=dict(nested=int((port.depth(x)>0).sum()),restored=int((x[:,:,0]==48).sum()),
                        exact=256,tail=2048)
    def add(name,i,m,n,z,t,v):
        g,k=i
        q=t['x'][:int(n)],t['y'][:int(n)]
        a=t['ok'] and eligible(z.get('cumulative',total(v['cost'],z['fee'])))
        require(z['prefix']==digest(canonical(q)) and z['artifact']==v['sha']==digest(v['raw'].encode())
                and z['ok']==a and z['q']==(z['hits']/6144 if a else 0.),'grade')
        key=name,k,n,m
        require(g not in rows[key],'duplicate')
        rows[key][g]=z
        work[name+'/head'].append(z['fee'])
        work[name+'/grade'].append(z['execution'])
    methods=fit.METHODS+rivals.RIVALS
    for name in DESIGNS:
        t,u=read('buy-'+name),read('check-'+name)
        for i,b in t.items():
            require(b['ok']==eligible(b['cost']) and b['moves']==576 and
                    digest(canonical([b['x'],b['y']]))==b['sha']==u[i]['sha'] and
                    not u[i]['additional_moves'],'buyer')
            work[name+'/acquire'].append(b['cost'])
            work[name+'/replay'].append(u[i]['buyer'])
        for phase,group in [('fit',fit.METHODS),('rivals',rivals.RIVALS)]:
            f=read(phase+'-'+name)
            scores=read('grade-'+phase+'-'+name)
            for i,b in t.items():
                s=scores[i]
                require(b['sha']==s['sha']==f[i]['sha'],'link')
                arms=f[i]['arms']
                require(set(arms)=={m+t for m in group for t in ('','-cold')},'competitors')
                for m,v in arms.items():
                    n=32 if m.endswith('-cold') else 16
                    raw={k:w for k,w in v.items() if k!='cost'}
                    require(v['prefix']==digest(canonical([b['x'][:n],b['y'][:n]]))
                            and u[i]['arms'][m]['release']==digest(canonical(raw)),'replay')
                    work[name+'/rebuild'].append(u[i]['arms'][m]['cost'])
                require(set(s['extras'])==({'oracle'} if phase=='fit' else set()),'reference')
                require(set(s['arms'])==set(arms)|set(s['extras']),'missing')
                for m,v in (arms|s['extras']).items():
                    work[name+'/'+m].append(v['cost'])
                    caps=s['arms'][m]
                    require(set(caps)==({'32'} if m.endswith('-cold') else {'16','32'}),'deadline')
                    for n,z in caps.items():
                        add(name,i,m,n,z,b,v)
    t=read('buy-active')
    f=read('service')
    service_cpu=defaultdict(dict)
    for i,s in read('grade-service').items():
        require(set(s['arms'])==set(service.MODES) and t[i]['sha']==f[i]['sha']==s['sha'],'service')
        for m,caps in s['arms'].items():
            for n,z in caps.items():
                add('service',i,m,n,z,t[i],f[i]['methods'][m][n])
                if n=='32':
                    work['service/'+m].append(z['cumulative'])
                    service_cpu[i[1]][m]=service_cpu[i[1]].get(m,[])+[z['cumulative']['cpu']]
    quality=defaultdict(dict)
    units=defaultdict(dict)
    for (name,k,n,m),a in rows.items():
        require(sorted(a)==list(range(FIRST,FIRST+8)),'observations')
        key='/'.join([name,k,n])
        scores=[a[g]['q'] for g in sorted(a)]
        units[key][m]=scores
        extra={label:100*fsum(a[g][label]/v[label] for g,v in regions.items())/8
               for label in ('nested','restored','exact','tail')}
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
                for m in sorted(set(x)-{'oracle'}):
                    effects['/'.join(['buyer',k,n,m,a,b])]=delta(x[m],y[m])
        for m,c in service_cpu[k].items():
            if m not in ('retain','final'):
                effects['cpu/'+k+'/'+m+'/retain']=delta([min(1,x/5) for x in c],
                    [min(1,x/5) for x in service_cpu[k]['retain']])
    require(len(effects)<50000,'allocation')
    count={s:sum(len(v) for key,v in rows.items() if key[0]==s) for s in (*DESIGNS,'service')}
    return dict(quality=quality,units=units,counts=count,denominators=regions,
                costs={k:totals(v) for k,v in work.items()},tests=len(effects),
                excludes_zero=sum(l>0 or u<0 for v,m,l,u in effects.values()),
                halfwidth=100*RAD,width_target=ceil(2*log(100000/.05)*256)),effects


if __name__=='__main__':
    report,effects=summarize()
    save('scores',report)
    save('contrasts',effects)
    print({k:v for k,v in report.items() if k not in ('units','denominators','costs','quality')})
