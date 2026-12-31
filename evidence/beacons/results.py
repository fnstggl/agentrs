"""Every public grade and every paired method comparison, kept by history."""
import gzip
from collections import defaultdict
from itertools import combinations
from math import ceil,log,fsum
from gauge.results import totals,delta,RAD,FAMILY
from . import fit,service
from .records import (FIRST,RULES,DESIGNS,read,digest,canonical,require,total,
                      eligible,pack,path,commit_once)


def summarize():
    rows=defaultdict(dict)
    costs=defaultdict(list)
    storage=defaultdict(int)
    latency=defaultdict(lambda:defaultdict(list))
    def add(b,i,m,t,v,n,r):
        g,k=i
        n=int(n)
        fee=r.get('cumulative',total(v['cost'],r['fee']))
        ok=t['ok'] and eligible(fee)
        require(r['artifact']==v['sha']==digest(v['raw'].encode()) and
                r['prefix']==digest(canonical([t['x'][:n],t['y'][:n]])) and
                r['ok']==ok and r['q']==(1-r['sse']/24576 if ok else 0) and
                int(r['error'][:1536],16).bit_count()+4*int(r['error'][1536:],16).bit_count()==r['sse']
                and 6144-int(r['error'],16).bit_count()==r['hits'],'grade')
        key=b,k,str(n),m
        require(g not in rows[key],'duplicate')
        rows[key][g]=r
        costs[b+'/head'].append(r['fee'])
        costs[b+'/execution'].append(r['execution'])
    for b in DESIGNS:
        t=read('buy-'+b)
        checks=read('check-'+b)
        for i,v in t.items():
            require(v['sha']==digest(canonical([v['x'],v['y']]))==checks[i]['sha'] and
                    v['moves']==448 and not checks[i]['additional_moves'] and
                    v['ok']==eligible(v['cost']),'tape')
            costs[b+'/buy'].append(v['cost'])
            costs[b+'/replay'].append(checks[i]['cost'])
        for stage,roster in [('base',fit.BASE),('challenge',fit.CHALLENGE)]:
            x=read(stage+'-'+b)
            y=read('grade-'+stage+'-'+b)
            for i,v in t.items():
                a=x[i]['arms']
                z=y[i]
                require(z['sha']==x[i]['sha']==v['sha'] and
                        set(a)=={m+s for m in roster for s in ('','-cold')} and
                        set(z['extras'])==({'oracle'} if stage=='base' else set()) and
                        set(z['arms'])==set(a)|set(z['extras']),'roster')
                costs[b+'/'+stage+'-grader'].append(z['cost'])
                for m,p in (a|z['extras']).items():
                    costs[b+'/'+m].append(p['cost'])
                    n=32 if m.endswith('-cold') else 16
                    if m!='oracle':
                        require(p['prefix']==digest(canonical([v['x'][:n],v['y'][:n]])),'fit timing')
                    c=z['arms'][m]
                    require(set(c)==({'32'} if n==32 else {'16','32'}),'timing')
                    for j,r in c.items():
                        add(b,i,m,v,p,j,r)
                        if m.startswith('identity'):
                            q=z['arms'][m.replace('identity','rival')][j]
                            require(q['prediction']==r['prediction'] and q['artifact']==r['artifact'],'identity')
    t=read('buy-sweep')
    x=read('service')
    for i,v in read('grade-service').items():
        require(v['sha']==x[i]['sha']==t[i]['sha'] and set(v['arms'])==set(service.METHODS),'service')
        for m,series in v['arms'].items():
            prior=digest(b'')
            for n in sorted(series,key=int):
                p=x[i]['methods'][m][n]
                r=series[n]
                require(p['pre']==prior and r['moves']==14*int(n),'handover')
                prior=p['post']
                storage[m]=max(storage[m],p['storage'])
                add('service',i,m,t[i],p,n,r)
                costs['service/'+m+'/'+n].append(r['cumulative'])
                if n=='32':
                    latency[i[1]][m].append(r['cumulative']['cpu'])
    quality=defaultdict(dict)
    units=defaultdict(dict)
    effects={}
    count=defaultdict(int)
    for (b,k,n,m),d in rows.items():
        require(sorted(d)==list(range(FIRST,FIRST+8)),'groups')
        key='/'.join([b,k,n])
        count[b]+=len(d)
        a=[d[g]['q'] for g in sorted(d)]
        units[key][m]=a
        quality[key][m]=dict(percent=100*fsum(a)/8,met=sum(v>=.95 for v in a),
                  perfect=sum(v==1 for v in a),failed=sum(not r['ok'] for r in d.values()),
                  floor=sum(r['floor'] for r in d.values()),
                  exact=100*sum(r['exact'] for r in d.values())/2048,
                  tail=100*(1-sum(r['tail'] for r in d.values())/49152),
                  relaxed=sum(r['relaxed'] for r in d.values()),
                  neutral=100*sum(r['neutral'] for r in d.values())/49152,
                  directions=100*sum(r['hits'] for r in d.values())/49152)
    for key,d in units.items():
        for a,b in combinations(sorted(set(d)-{'oracle'}),2):
            effects[key+'/'+a+'/'+b]=delta(d[a],d[b])
    for k in RULES:
        for n in ('16','32'):
            for a,b in combinations(DESIGNS,2):
                x,y=(units['/'.join([j,k,n])] for j in (a,b))
                for m in sorted(set(x).intersection(y)-{'oracle'}):
                    effects['/'.join(['buyer',k,n,m,a,b])]=delta(x[m],y[m])
        for m in ('fresh','cache'):
            effects['cpu/'+k+'/'+m+'/increment']=delta([.8*min(1,t/5) for t in latency[k][m]],
                                  [min(1,t/5) for t in latency[k]['increment']])
    require(len(effects)<=FAMILY,'allocation')
    return dict(quality=quality,units=units,counts=count,max_storage=storage,
                costs={k:totals(v) for k,v in costs.items()},tests=len(effects),
                excludes_zero=sum(l>0 or u<0 for v,m,l,u in effects.values()),
                halfwidth=100*RAD,width_target=ceil(2*log(2*FAMILY/.05)*256)),effects


def save(stage,data):
    p=path(stage)
    if p.exists():
        require(gzip.decompress(p.read_bytes())==canonical(data),stage)
    else:
        commit_once(p,pack(data))


if __name__=='__main__':
    scores,effects=summarize()
    save('scores',scores)
    save('contrasts',effects)
    print({k:v for k,v in scores.items() if k not in ('quality','units','costs')})
