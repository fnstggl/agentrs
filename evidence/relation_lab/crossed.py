"""Post hoc graph-only swap. Refit from the original observations on each side."""
from panel import process,freeze
from host import family,test,check
from bundle import unpack
from synth import compile_graph
from collections import Counter,defaultdict
import json

with process('grade.py') as (send,receive):
    for cap in (16,32):
        counts=defaultdict(Counter)
        for line in unpack('finaldata').splitlines():
            r=json.loads(line)
            if len(r['pair'])!=2:continue
            k,seed=r['task'],r['seed']
            c=counts[k]
            f=family(k,seed)
            left,right=r['pair']
            path=[v['arms']['live'] for v in r['pair']]
            check(path[0]['initial']==path[1]['initial'] and path[0]['events'][0]==path[1]['events'][0])
            c.update(distinct=int(path[0]['lock']!=path[1]['lock']))
            gains=[]
            for j,record in enumerate(r['pair']):
                own=path[j]
                x,y,_=test(f[j],seed+36000)
                score=[]
                for a in (own,path[1-j]):
                    graph=compile_graph(freeze(a['log'][-1]['g']))
                    send([graph,own['x'][:cap],own['y'][:cap],x])
                    head,p=receive()
                    score.append(sum(i==z for i,z in zip(p,y,strict=True)))
                check(score[0]==record['scores']['live'+str(cap)][0])
                c.update(own=score[0],swapped=score[1])
                gains.append(score[0]-score[1])
            c.update(pairedWins=int(min(gains)>0),pairedLosses=int(max(gains)<0))
        print(cap,{k:dict(v) for k,v in counts.items()})
