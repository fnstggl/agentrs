"""Same-history paired comparisons. A pilot can reject a source for superiority."""
from collections import defaultdict
from itertools import combinations
from math import fsum, log, sqrt
import gzip,json,sys
from .records import read,LAWS,canonical,digest,require,path,pack,commit_once
from .grade import STAGES,BUYERS

RADIUS=sqrt(2*log(2*100000/.05)/8)


def expenses(bills):
    return dict(calls=len(bills),cpu=fsum(c['cpu'] for c in bills),wall=fsum(c['wall'] for c in bills),
                peak=max(c['kib'] for c in bills),slowest=max(c['cpu'] for c in bills))


def report():
    data,compare,totals={},[],defaultdict(list)
    frontier=read('frontier')
    for row in frontier.values():
        require(row['score']['hits']==5632 and row['prices']['actions']==2010,'frontier')
        for k,c in row['costs'].items():
            totals['frontier-'+k].append(c)
    totals['goals']=[x['cost'] for x in read('goals').values()]
    support=json.loads(gzip.decompress(path('support').read_bytes()))
    results=defaultdict(list)
    bills={}
    detail={}
    for b in BUYERS:
        tapes=read('tapes-'+b)
        repeat=read('repeat-'+b)
        fits={m:read(m+'-'+b) for m in STAGES}
        grades=read('grade-'+b)
        again={m:read('again-'+m+'-'+b) for m in (['group','rival'] if b=='rival' else ['group'])}
        totals['support'].append(support[b]['cost'])
        work=defaultdict(list)
        stats=defaultdict(int)
        for key,t in tapes.items():
            k=t['k']
            q=grades[key]
            require(t['sha']==repeat[key]['sha']==q['sha'] and repeat[key]['actions']==0,'audit')
            require(repeat[key]['replay']==digest(canonical({k:v for k,v in t.items() if
                        k not in ('cost','g','k')})),'purchase')
            work['buy'].append(t['cost'])
            work['playback'].append(repeat[key]['cost'])
            work['execute'].extend(q['execution'].values())
            stats['actions']+=t['prices']['32']['actions']
            for row in t['log']:
                for u in ('cpu_stop','clip_events','isolated'):
                    stats['buy_'+u]+=row['work'].get(u,0)
            for m,fit in fits.items():
                unit=fit[key]
                if m in again:
                    a=again[m][key]
                    require(a['path']==digest(canonical(unit['log'])) and a['released']==
                            {u:v['sha'] for u,v in unit['arms'].items()},'fit replay')
                    work['replay-'+m].append(a['cost'])
                if m=='rival':
                    for item in unit['log'].values():
                        for u in ('cpu_stop','clip_events','fallbacks','paid_miss','attempted','compatible'):
                            stats['fit_'+u]+=item[u]
                for name,a in unit['arms'].items():
                    if 'fit' in a and '-first' not in name:
                        work['search-'+m].append(a['fit'])
                    work['emit'].append(a.get('emission',a['cost']))
                    stats['max_nodes']=max(stats['max_nodes'],a['nodes'])
                    stats['max_units']=max(stats['max_units'],a['units'])
                    stats['max_cells']=max(stats['max_cells'],a['cells'])
                    for n,z in q['arms'][name].items():
                        if not name.endswith('-cold') and n=='32':
                            first=q['arms'][name]['16']
                            require(all(first[u]==z[u] for u in ('head','artifact','raw','prediction','hits')),
                                    'frozen refit')
                        work['readout'].append(z['cost'])
                        require(z['artifact']==a['sha'] and z['hits']==z['iid']+z['subset']
                                and z['inverse']==0 and z['q']==z['hits']/5632,'score')
                        stats['failed']+=int(not z['ok'])
                        if name=='oracle':
                            require(z['hits']==5632 and z['paid_wrong']==0,'privileged')
                        results[b,k,n,name].append(z)
        bills[b]={k:expenses(d) for k,d in work.items()}
        detail[b]=dict(stats)
        for k,d in work.items():
            totals[k].extend(d)
    values=defaultdict(dict)
    for (b,k,n,m),rows in results.items():
        require(len(rows)==8,'groups')
        hits=[z['hits'] for z in rows]
        values[b,k,n][m]=hits
        v={t:sum(z[t] for z in rows) for t in ('hits','iid','subset','whole','final','inverse',
               'paid_wrong','head_floor','exact','policy')}
        v['wrong']=[z['wrong'] for z in rows]
        v['at_target']=sum(z['q']>=.95 for z in rows)
        v['hits_by_group']=hits
        data['/'.join((b,k,n,m))]=v
    for (b,k,n),x in values.items():
        for (a,l),(c,r) in combinations(sorted(x.items()),2):
            delta=[i-j for i,j in zip(l,r)]
            gap=sum(delta)/45056
            compare.append([b,k,n,a,c,delta,100*gap,100*max(-1,gap-RADIUS),100*min(1,gap+RADIUS)])
    require(len(compare)<=100000 and len(data)*8==6800,'family')
    return dict(bills=bills,total={k:expenses(d) for k,d in totals.items()},
                detail=detail,radius=RADIUS,results=data,contrasts=compare)


if __name__=='__main__':
    r=report()
    if '--save' in sys.argv:
        commit_once(path('report'),pack(r))
    else:
        require(canonical(r)==gzip.decompress(path('report').read_bytes()),'readback')
    print('contrasts',len(r['contrasts']),'radius',r['radius'])
    for b in BUYERS:
        print(b,r['detail'][b])
        for k in LAWS[3:]:
            print(k,' '.join(m+' '+str(r['results'][f'{b}/{k}/32/{m}']['hits'])
                 for m in ['random','single','group-first','group','deep','rival','group-cold','rival-cold']))
    for k,c in r['total'].items():
        print(k,c['calls'],round(c['cpu'],4),round(c['slowest'],4),c['peak'])
