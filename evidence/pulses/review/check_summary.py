"""Cross-check public aggregate, including orientation-invariant vector distance."""
from collections import Counter
from math import comb,log,sqrt
from pathlib import Path
import json
import sys
if __package__:
    from . import check_traces as t,check_deploy as d
else:
    import check_traces as t,check_deploy as d


def timing(rows):
    a=t.clock([row['cost'] for row in rows])
    a['peak_kib']=a.pop('peak')
    return a


def summary(root):
    path=root/'results.json'
    report=json.loads(path.read_bytes())
    table=report['summary']
    stamps={}
    methods=[]
    exact={}
    refs=json.loads(Path(__file__).with_name('check_deploy.json').read_bytes())
    oracle=json.loads(Path(__file__).with_name('check_reading.json').read_bytes())
    def source(arm,buyer):
        file=root/f'{arm}-{buyer}.json.gz'
        stamps[file.name]=t.sha(file.read_bytes())
        return t.archive(root,arm,buyer)
    for buyer,receipt in oracle.items():
        clock=report['clocks'][buyer]
        rows,grades=source('tapes',buyer),source('grade-oracle',buyer)
        t.check([t.sha(rows),t.sha(grades)]==receipt['archives'],'oracle commitments')
        t.check(clock['collect']==timing(rows) and timing(grades)==clock['oracle'] and
                sum(row['bill']['32']['actions'] for row in rows)==clock['actions'],'oracle clock')
        for k in t.LAWS:
            t.check(receipt['summary'][k]['hits']==report['correct'][buyer][k],'oracle totals')
    for pair,receipt in refs.items():
        arm,buyer=pair.split('-')
        fits=source(arm,buyer)
        reports=source('grade-'+arm,buyer)
        fees=report['clocks'][buyer][arm]
        t.check([t.sha(fits),t.sha(reports)]==receipt['archives'][1:],'archive commitments')
        t.check(fees['fit']==timing([f for row in fits for f in row['caps'].values()])
                and fees['grade']==timing(reports),'suite timing')
        for name in d.METHODS[arm]:
            tag=buyer+'-'+name
            methods.append(tag)
            exact[tag]={}
            for k in t.LAWS:
                record=table[tag][k]
                v=receipt['laws'][k][name]
                t.check(record['failed']==0 and v['hits']==record['hits'] and
                        v['solved']==record['solved'] and v['groups_sha']==t.sha(record['by_group'])
                        and v['mean_absolute']==[round(q,10) for q in record['absolute']],'score')
                cols=[record[m] for m in ('freeze','reopen')]
                first=[[a or 0,b or 0] for a,b in zip(*(z['first'] for z in cols),strict=True)]
                t.check(v['first_sha']==t.sha(first) and [q['censored'] for q in cols]==v['censored']
                        and [q['capped'] for q in cols]==v['mean_capped'],'stopping')
                points=[(a-b)*100/1024 for a,b in zip(v['hits'],table['star-star'][k]['hits'])]
                t.check(max(abs(a-b) for a,b in zip(points,report['points_minus_star'][tag][k]))<1e-10,
                        'point results')
                if k in t.LAWS[3:]:
                    trial=[]
                    found=[0,0]
                    for row,grade in zip(fits,reports,strict=True):
                        if row['k']!=k:
                            continue
                        u=t.world(row['g'],k)['v']
                        info=[]
                        for j,(key,label) in enumerate([('16','16'),('32','cold')]):
                            model=row['caps'][key]['models'][name]
                            w=model['v']
                            dist=sum(i*i+l*l for i,l in zip(w,u))-2*abs(sum(i*l for i,l in zip(w,u)))
                            matched=model['kind']==k
                            err=grade['caps'][label][name]['absolute']
                            info.append(dict(mode=model['kind'],right=matched,distance2=dist,
                                             exact=matched and dist==0,goal_error=err))
                            found[j]+=int(matched and dist==0)
                        trial.append(info)
                    t.check(trial==report['diagnostics'][tag][k],'parameter distance')
                    exact[tag][k]=found
    n=len(methods)
    m=len(t.LAWS)*(comb(n,2)+comb(2*n,2))
    radius=sqrt(2*log(40*m)/len(t.GROUPS))
    t.check(set(methods)==set(table) and report['methods']==n and m==report['M'] and
            report['radius']==radius and report['sources']==stamps,'multiplicity or sources')
    return dict(summary=t.sha(path.read_bytes()),methods=n,comparisons=m,radius=radius,
                exact=exact,sources=len(stamps))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(t.canonical(summary(folder)).decode())
