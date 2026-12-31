"""Count all requests and match the reconstructed votes before comparing work."""
from collections import Counter
import json
from work.route import require,canonical,digest,commit_once
from changeover.result import timing
from .collect import read,ROOT,file
from .service import TIMES,METHODS


def report():
    setup=json.loads((ROOT/'service_setup.json').read_bytes())
    raw,g=read('service','challenge'),read('grade-service','challenge')
    table={}
    for sched,deadlines in [('four',TIMES),('one',[32])]:
        records={}
        for arm in METHODS:
            key=sched+'-'+arm
            work,memory,costs=Counter(),[],[]
            missed=0
            by_h=[0.]*4
            for q,unit in raw.items():
                s=unit['requests'][key]
                require(set(s['calls'])==set(map(str,deadlines)),'requests')
                c=s['cost']
                total=c['cpu']+setup['cpu']
                by_h[unit['h']]+=total
                costs.append(c)
                ok=total<=15*len(deadlines) and max(c['kib'],setup['kib'])<=4194304
                for i,n in enumerate(map(str,deadlines)):
                    u=s['calls'][n]
                    work.update(u['work'])
                    memory.append(u['memory'])
                    ok &= u['clock']['cpu']+(0 if i else setup['cpu'])<=15
                    require(g[q]['grades'][key][n]==g[q]['grades']['four-live'][n],'output')
                    require(u['sha']==unit['requests']['four-live']['calls'][n]['sha'],'graph')
                missed+=int(not ok)
            records[arm]=dict(counts=dict(work),by_h=by_h,charged=sum(by_h),
                peak=max(memory),failed=missed,**timing(costs),calls=len(memory))
        compare={}
        for k,r in records.items():
            a=records['live']
            compare[k]=dict(saving=1-a['charged']/r['charged'],
                   by_h=[1-x/y for x,y in zip(a['by_h'],r['by_h'])])
        table[sched]=dict(records=records,compare=compare)
    return dict(setup=setup,schedules=table,grade=timing(u['cost'] for u in g.values()),
                archives={a:digest(file(a,'challenge').read_bytes()) for a in
                           ('tapes','distill','service','grade-service')})


if __name__=='__main__':
    z=report()
    commit_once(ROOT/'cache.json',canonical(z)+b'\n')
    for k,d in z['schedules'].items():
        for m,v in d['records'].items():
            print(k,m,v['cpu'],v['charged'],v['peak'],v['failed'],v['counts']['integrations'])
