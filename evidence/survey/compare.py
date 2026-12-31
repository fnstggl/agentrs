"""Paired endpoint readback, all released competitors and diagnostics."""
from collections import defaultdict
from itertools import combinations
from math import fsum,log,sqrt
import gzip,json,sys
from .records import require,digest,canonical,read,pack,path,commit_once
from .grade import BUYERS
from .release import REFERENCE

RAD=sqrt(2*log(2*100000/.05)/8)


def costs(values):
    return dict(n=len(values),cpu=fsum(z['cpu'] for z in values),wall=fsum(z['wall'] for z in values),
          peak=max(z['kib'] for z in values),maximum=max(z['cpu'] for z in values))


def calculate(stages):
    tally=defaultdict(list)
    bills={}
    logs={}
    for b in BUYERS:
        tapes,checks=read('tapes-'+b),read('repeat-'+b)
        work=defaultdict(list)
        detail=defaultdict(int)
        for i,t in tapes.items():
            item={k:v for k,v in t.items() if k not in ('g','k','cost')}
            require(checks[i]['replay']==digest(canonical(item)) and checks[i]['actions']==0,'playback')
            work['buy'].append(t['cost'])
            work['repeat'].append(checks[i]['cost'])
            detail['actions']+=t['prices']['32']['actions']
        for s in stages:
            grades=read('grade-'+s+'-'+b)
            fits=read(s+'-'+b)
            for i,v in grades.items():
                g,k=i
                a=fits[i]
                require(v['sha']==a['sha']==tapes[i]['sha'],'join')
                work[s+'-execute'].extend(v['execution'].values())
                require(a['arms'].keys()==v['arms'].keys(),'members')
                for n,z in a['log'].items():
                    if s in ('phase','rival'):
                        detail[s+'-fallback']+=z[s]['fallback']
                    if 'full' in z:
                        work[s+'-all'].append(z['full'])
                    if 'candidates' in z:
                        detail['candidates']+=len(z['candidates'])
                        if k.lower() in REFERENCE:
                            possible=[c['code'] for c in z['candidates']]
                            detail['target-present']+=int(REFERENCE[k.lower()] in possible)
                for m,d in v['arms'].items():
                    entry=a['arms'][m]
                    work['standalone-'+s].append(entry['cost'])
                    work[s+'-emit'].append(entry.get('emission',entry['cost']))
                    if s!='learn' and 'fit' in entry:
                        work['fit-'+m.removesuffix('-cold')].append(entry['fit'])
                    detail['max_nodes']=max(detail['max_nodes'],entry['nodes'])
                    detail['max_cells']=max(detail['max_cells'],entry['cells'])
                    detail['max_units']=max(detail['max_units'],entry['units'])
                    if not m.endswith('-cold'):
                        require(all(d['16'][h]==d['32'][h] for h in
                                  ('prediction','head','artifact','hits')),'freeze')
                    for n,r in d.items():
                        require(r['artifact']==entry['sha'] and r['q']==r['hits']/3072 and
                                r['iid']+r['persistence']==r['hits'] and not r['inverse'],'grade')
                        work[s+'-head'].append(r['cost'])
                        detail['failed']+=int(not r['ok'])
                        if m=='oracle':
                            require(r['hits']==3072,'ceiling')
                        if s=='learn' and (n=='16' or m.endswith('-cold')):
                            require(not r['paid_wrong'],'paid fit')
                        tally[b,k,n,m].append(r)
        bills[b]={h:costs(c) for h,c in work.items()}
        logs[b]=dict(detail)
    columns=defaultdict(dict)
    summary={}
    for (b,k,n,m),rows in tally.items():
        require(len(rows)==8,'coverage')
        hits=[r['hits'] for r in rows]
        columns[b,k,n][m]=hits
        v={key:sum(z[key] for z in rows) for key in
           ('ok','hits','iid','persistence','whole','inverse','paid_wrong','head_floor','law')}
        v.update(group_hits=hits,wrong=[z['wrong'] for z in rows],service=sum(z['q']>=.95 for z in rows))
        summary['/'.join((b,k,n,m))]=v
    contrasts=[]
    for (b,k,n),table in columns.items():
        for (left,x),(right,y) in combinations(sorted(table.items()),2):
            delta=[i-j for i,j in zip(x,y)]
            d=sum(delta)/24576
            contrasts.append([b,k,n,left,right,delta,100*d,100*max(-1,d-RAD),100*min(1,d+RAD)])
    require(len(contrasts)<=100000,'family')
    return dict(stages=stages,bills=bills,radius=RAD,logs=logs,grades=len(tally)*8,
                summary=summary,contrasts=contrasts)


if __name__=='__main__':
    r=calculate(['plain','rival','phase','learn'])
    if '--save' in sys.argv:
        commit_once(path('first'),pack(r))
    else:
        require(canonical(r)==gzip.decompress(path('first').read_bytes()),'report')
    print(r['grades'],len(r['contrasts']),r['radius'])
    for b in BUYERS:
        print(b,r['logs'][b])
        for k in ['Lag','Run']:
            print(k,' '.join(m+' '+str(r['summary'][f'{b}/{k}/32/{m}']['hits']) for m in
                   ('flat','multiple','phase','phase-cold','prior','init','scramble','hundred',
                    'thousand','fill','score','live','live-cold')))
