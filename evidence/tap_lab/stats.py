from pack import unpack
import json
from core import FLAT,table,classify
from learner import graph
from collections import Counter
from statistics import mean

def show():
    A={(i,n):a for i,n,a in map(json.loads,open('all.txt'))}
    records=list(map(json.loads,unpack('data').splitlines()))
    for name in ('cascade','mixed','misleading','keep','relabel'):
        cases=[r for r in records if r['name']==name]
        print(name,len(cases),'arm, whole /1024, bits /10240, all histories correct /8, total errors /262144')
        for k in cases[0]['scores']:
            v=[r['scores'][k] for r in cases]
            errors=[A[r['seed'],name][k] for r in cases]
            print(k,sum(r[0] for r in v),sum(r[1] for r in v),errors.count(0),sum(errors))
        for m in cases[0]['arms']:
            aa=[r['arms'][m] for r in cases]
            buys=[x for a in aa for x in a['buys']]
            print(m,'mean CPU ms (episode and host wait excluded from each other)',round(mean(a['cpu'] for a in aa)/1e6,2),
                  'rival predictions differ',sum(b['forecast'][0]!=b['forecast'][1] for b in buys),
                  'mean circuit-word work through 16 (main only)',mean(a['episode']['events'][-1]['work'] for a in aa))
        for r in cases:
            a=r['arms']['primary']
            h=a['episode']['events'][-1]
            b=graph(a['rivals']['16']['pool']['best'][0])
            l,_=classify(table(a['words'][:16]),a['labels'][:16])
            print(r['seed'],'train errors',h['best'][1],'pool inner in beam',FLAT.index(b[0]) in h['opened'],
                'pool inner rank with ties',sum(l<l[FLAT.index(b[0])])+1,'lock=restart',r['scores']['primary16'][3]==r['scores']['cold16'][3])
if __name__=='__main__':
    show()
