"""Paired contrasts by installation, with replay and oracle decisions kept distinct."""
import gzip
from collections import defaultdict
from itertools import combinations
from math import ceil,log,fsum
from gauge.results import delta,totals,FAMILY,RAD
from .records import FIRST,RULES,DESIGNS,read,digest,canonical,require,eligible,total,pack,path,commit_once


def analyze():
    seals={}
    costs=defaultdict(list)
    data=defaultdict(dict)
    misses=0
    bridges=[]
    def load(stage):
        seals[stage]=digest(path(stage).read_bytes())
        return read(stage)
    for b in DESIGNS:
        tapes=load('buy-'+b)
        for row in tapes.values():
            require(row['moves']==1696 and row['sha']==digest(canonical([row['x'],row['y']]))
                    and row['ok']==eligible(row['cost']),'purchase')
            costs['buyer'].append(row['cost'])
            costs['replay'].append(row['replay'])
        stages=['base']+{'isolate':['conditional'],'rival':['challenge']}.get(b,[])
        for stage in stages:
            f=load(stage+'-'+b)
            for i,z in load('grade-'+stage+'-'+b).items():
                t,r=tapes[i],f[i]
                g,k=i
                require(t['sha']==z['sha']==r['sha'],'tape')
                costs[stage+'/grade'].append(z['cost'])
                for m,v in (r['arms']|z['extras']).items():
                    price=stage+('/oracle' if m=='oracle' else '/fit')
                    costs[price].append(v['cost'])
                    if m.startswith('rival'):
                        require(v['work']['complete'] and v['work'].get('full_bank',True),'witness coverage')
                        bridges.append([g,k,m,v['work']['count'],v['work'].get('tested',0)])
                    q=z['arms'][m]
                    require(set(q)==({'32'} if m.endswith('-cold') else {'16','32'}),'grades')
                    for n,score in q.items():
                        ok=t['ok'] and eligible(total(v['cost'],score['fee']))
                        require(v['sha']==score['artifact']==digest(v['raw'].encode()) and ok==score['ok']
                                and score['q']==(sum(score['strata'])/256 if ok else 0.)
                                and score['prefix']==digest(canonical([t['x'][:int(n)],t['y'][:int(n)]])),
                                'deployment')
                        misses+=not ok
                        data[b,k,n,stage+'.'+m][g]=score
    money=defaultdict(dict)
    load('middle')
    for i,v in load('service').items():
        g,k=i
        costs['final'].append(v['final'])
        for n,decisions in v['steps'].items():
            for m,r in decisions.items():
                score=r['result']
                require(score['prediction']==decisions['fresh']['result']['prediction'],'service')
                misses+=not score['ok']
                data['service',k,n,m][g]=score
                costs['service/'+m].append(r['cost'])
                if n=='32':
                    money[k,m][g]=r['cumulative']['cpu']
    units=defaultdict(dict)
    table=defaultdict(dict)
    count=0
    for (b,k,n,m),scores in data.items():
        require(sorted(scores)==list(range(FIRST,FIRST+8)),'all groups')
        key='/'.join([b,k,n])
        a=[scores[g]['q'] for g in sorted(scores)]
        count+=len(a)
        units[key][m]=a
        table[key][m]=dict(percent=100*fsum(a)/8,perfect=a.count(1.),
            strata=[fsum(r['strata'][j] if r['ok'] else 0 for r in scores.values())/10.24
                    for j in range(2)])
    effects={}
    for key,d in units.items():
        for a,b in combinations(sorted(m for m in d if '.identity' not in m and '.oracle' not in m),2):
            effects[key+'/'+a+'/'+b]=delta(d[a],d[b])
    for k in RULES:
        for n in ('16','32'):
            for a,b in combinations(DESIGNS,2):
                x,y=(units['/'.join((j,k,n))] for j in (a,b))
                for m in set(x)&set(y)-{'base.oracle'}:
                    effects['/'.join(('purchase',k,n,m,a,b))]=delta(x[m],y[m])
        for a,b in [('fresh','cache'),('cache','increment')]:
            effects['/'.join(('cpu',k,a,b))]=delta(
                [.8*min(1,t/20)for g,t in sorted(money[k,a].items())],
                [min(1,t/20)for g,t in sorted(money[k,b].items())])
    require(len(effects)<=FAMILY,'allocation')
    return dict(files=seals,units=units,table=table,compatible=bridges,grades=count,misses=misses,
                costs={n:totals(c)for n,c in costs.items()},comparisons=len(effects),
                excludes_zero=sum(l>0 or u<0 for v,m,l,u in effects.values()),
                radius=100*RAD,groups_needed=ceil(2*log(2*FAMILY/.05)*256)),effects


if __name__=='__main__':
    a,e=analyze()
    for name,x in [('scores',a),('contrasts',e)]:
        if path(name).exists():
            require(gzip.decompress(path(name).read_bytes())==canonical(x),'reproduction')
        else:
            commit_once(path(name),pack(x))
    print({k:v for k,v in a.items() if k not in ('files','units','table','compatible')})
