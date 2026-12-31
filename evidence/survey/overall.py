"""All survey endpoint readouts. Extended analysis is descriptive only."""
from collections import defaultdict
from itertools import combinations
from math import log,sqrt,ceil
import gzip,json,sys
from . import compare
from .grade import BUYERS
from .policy import SCHEDULES
from .records import path,pack,canonical,require,commit_once,digest,ROOT,read,LAWS

STAGES=['plain','rival','phase','learn','relation','project']
FAMILY=200000
RAD=sqrt(2*log(2*FAMILY/.05)/8)


def diff(x,y,scale=3072):
    require(len(x)==len(y)==8,'pairing')
    v=[a-b for a,b in zip(x,y)]
    d=sum(v)/(8*scale)
    return [v,100*d,100*max(-1,d-RAD),100*min(1,d+RAD)]


def tally():
    data={}
    records={}
    bills={}
    logs={}
    for b in (*BUYERS,*SCHEDULES):
        # Use the unchanged original endpoint and cost checks for one
        # schedule at a time. Keep the expanded family entirely separate.
        try:
            compare.BUYERS=(b,)
            r=compare.calculate(STAGES)
        finally:
            compare.BUYERS=BUYERS
        data.update(r['summary'])
        bills[b]=r['bills'][b]
        logs[b]=r['logs'][b]
        for name,item in r['summary'].items():
            _,k,n,m=name.split('/')
            records[b,k,n,m]=item['group_hits']
    other=json.loads((ROOT/'review'/'active_effects.json').read_bytes())
    require(digest(canonical(data))==other['total_hash'] and len(data)*8==other['records'],'reader')
    within=defaultdict(dict)
    across=defaultdict(dict)
    for (b,k,n,m),v in records.items():
        within[b,k,n][m]=v
        across[k,n,m][b]=v
    contrasts=[]
    for tag,d,num in (('solver',within,'within_schedule'),('buyer',across,'cross_same_arm')):
        start=len(contrasts)
        for key,table in sorted(d.items()):
            for (a,x),(b,y) in combinations(sorted(table.items()),2):
                contrasts.append([tag,*key,a,b,*diff(x,y)])
        require(len(contrasts)-start==other[num],'cardinality')
    require(100000<len(contrasts)<FAMILY,'exploratory only')
    return dict(stages=STAGES,grades=len(data)*8,summary=data,logs=logs,bills=bills,
        family_exceeded=True,descriptive_family=FAMILY,radius=RAD,contrasts=contrasts,
        histories_for_radius={str(m):ceil(2*log(2*FAMILY/.05)/m**2) for m in (.01,.02,.04)})


def show(r):
    print(r['grades'],len(r['contrasts']),r['radius'],r['histories_for_radius'])
    print('failed',sum(q['failed'] for q in r['logs'].values()))
    for k in ('Lag','Run'):
        for b in r['bills']:
            def total(m,n=16):
                return r['summary'][f'{b}/{k}/{n}/{m}']['hits']
            print(k,b,*map(total,['flat','init','hundred','thousand','scramble','live','direct','projected']),
                  total('direct-cold',32),total('marginal-cold',32))
    for b,v in r['bills'].items():
        print(b,v['buy']['cpu'],v['repeat']['cpu'],
            max(s['maximum'] for j,s in v.items() if j.startswith('standalone-')),
            max(s['peak'] for j,s in v.items() if j.startswith('standalone-')))


if __name__=='__main__':
    q=tally()
    if '--save' in sys.argv:
        commit_once(path('overall'),pack(q))
    else:
        require(canonical(q)==gzip.decompress(path('overall').read_bytes()),'readback')
    show(q)
