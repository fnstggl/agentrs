"""Development effects for the full panel, keeping real ties and all misses."""
import gzip
from collections import defaultdict
from itertools import combinations
from math import fsum,ceil,log
from gauge.results import delta,totals,RAD,FAMILY
from .records import (FIRST,RULES,DESIGNS,read,canonical,digest,require,path,
                      commit_once,pack,eligible,total)
from . import fit,rivals,learn,preserve,gates,service

MAIN={'fit':fit.METHODS,'rivals':rivals.RIVALS,'gates':gates.MODES}
OVERRIDES={'learn':set(learn.LEARN)|set(learn.EDITS)|{'identity','live-cold',
           'live-long-cold','disabled-cold','disabled-long-cold'},'preserve':set(preserve.ARMS)}
LATE={'frozen','held','open','fresh','rival','repeat24','neutral24','replay24',
      'repeat','replay','neutral','mutate'}
RECEIVE={'none','deleted','intact','wrong','mislead','restore'}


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
                and z['ok']==ok and z['q']==(z['hits']/9216 if ok else 0.)
                and int(z['mask'],16).bit_count()==z['hits'],'grade')
        key=name,k,str(n),m
        require(g not in rows[key],'duplicate')
        rows[key][g]=z
        work[name+'/head'].append(z['fee'])
        work[name+'/grade'].append(z['execution'])
    for name in DESIGNS:
        t,u=read('buy-'+name),read('check-'+name)
        for i,b in t.items():
            require(b['ok']==eligible(b['cost']) and b['moves']==832 and
                    digest(canonical([b['x'],b['y']]))==b['sha']==u[i]['sha'] and
                    not u[i]['additional_moves'],'buyer')
            work[name+'/acquire'].append(b['cost'])
            work[name+'/replay'].append(u[i]['buyer'])
            for v in u[i]['checks'].values():
                work[name+'/rebuild'].append(v['cost'])
        for phase in (('fit','rivals','learn','preserve','gates')
                      if name in ('plain','active') else ('fit','rivals')):
            f=read(phase+'-'+name)
            scores=read('grade-'+phase+'-'+name)
            for i,b in t.items():
                s=scores[i]
                require(b['sha']==s['sha']==f[i]['sha'],'link')
                arms=f[i]['arms']
                roster=OVERRIDES.get(phase) or {m+u for m in MAIN[phase] for u in ('','-cold')}
                require(set(arms)==roster and set(s['extras'])==({'oracle'} if phase=='fit' else set())
                        and set(s['arms'])==set(arms)|set(s['extras']),'roster')
                for m,v in (arms|s['extras']).items():
                    work[name+'/'+m].append(v['cost'])
                    n=32 if m.endswith('-cold') else 16
                    if m!='oracle':
                        require(v['prefix']==digest(canonical([b['x'][:n],b['y'][:n]])),'fit timing')
                    caps=s['arms'][m]
                    require(set(caps)==({'32'} if n==32 else {'16','32'}),'deadline')
                    for n,z in caps.items():
                        add(name,i,m,n,z,b,v)
                work[name+'/grader-'+phase].append(s['cost'])
    for name,start in (('receive',773500),('late',773600),('narrow',773700)):
        data=read(name,start)
        for i,mark in read('grade-'+name,start).items():
            f=data[i]
            b=f if name=='receive' else dict(f['tapes']['actual'],ok=f['ok'])
            want=RECEIVE if name=='receive' else LATE
            require(f['sha']==mark['sha']==b['sha'] and set(mark['arms'])==set(f['arms'])==want,'link')
            work[name+'/acquire'].append(f['cost'] if name=='receive' else f['acquire'])
            for m,caps in mark['arms'].items():
                v=f['arms'][m]
                work[name+'/'+m].append(v['cost'])
                require(set(caps)==({'8'} if name=='receive' else {'16','32'} if m=='frozen' else {'32'}),
                        'diagnostic deadline')
                for n,z in caps.items():
                    add(name,i,m,n,z,b,v)
                if name!='receive':
                    a=dict(f['tapes'][v['branch']],ok=f['ok'])
                    add(name+'-own',i,m,v['n'],mark['local'][m],a,v)
    t=read('buy-active')
    f=read('service')
    for i,s in read('grade-service').items():
        require(set(s['arms'])==set(service.METHODS) and t[i]['sha']==f[i]['sha']==s['sha'],'service')
        for m,caps in s['arms'].items():
            prev=b'{}'
            for n in sorted(caps,key=int):
                z=caps[n]
                v=f[i]['methods'][m][n]
                require(digest(prev)==v['pre'] and z['moves']==26*int(n),'state')
                prev=canonical(v['state'])
                require(digest(prev)==v['post'] and len(prev)==v['storage'],'storage')
                storage[m].append(v['storage'])
                add('service',i,m,n,z,t[i],v)
                work['service/'+m+'/'+n].append(z['cumulative'])
                if n=='32':
                    service_cpu[i[1]][m].append(z['cumulative']['cpu'])
    quality=defaultdict(dict)
    units=defaultdict(dict)
    for (name,k,n,m),a in rows.items():
        first={'receive':773500,'late':773600,'narrow':773700}.get(name.removesuffix('-own'),FIRST)
        require(sorted(a)==list(range(first,first+8)),'histories')
        key='/'.join([name,k,n])
        scores=[a[g]['q'] for g in sorted(a)]
        units[key][m]=scores
        extra=dict(tail=100*sum(w['tail'] for w in a.values())/(8*3072),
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
            if m not in ('retain','final','single'):
                effects['cpu/'+k+'/'+m+'/retain']=delta([.8*min(1,x/5) for x in c],
                    [min(1,x/5) for x in service_cpu[k]['retain']])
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
