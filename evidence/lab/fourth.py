"""Paired executable input binding for the C11 panel, limited to signed projections."""
from .panel import archive,weights,Rolling,compare,STAGES,press,READ,Margins,features
from .graph import Program,check
from .cost import Meter
from dataclasses import asdict
from pathlib import Path
import json,sys


class Binding(Rolling):
    def export(self,v):
        # Choose a single input binding by training mismatch, then fit its sign anew.
        def error(j,b):
            return sum(((x>>j)&1)^b^y for x,y in self.data)
        j=min(range(6),key=lambda i:min(error(i,0),error(i,1)))
        sign=min((0,1),key=lambda b:error(j,b))
        raw=Program(dict(initial=[],nodes=[['input'],['gather',0,[(x>>j)&1 for x in range(64)]],
              ['gather',1,[sign^self.target,1^sign^self.target]]],out=2)).dump()
        table=Program.load(raw).run(list(range(64)))
        check(table==super().export(v))
        self.meter.add('deployment',proposals=6,rejected=5,stored=len(raw),simulations=64)
        return table


def fourth(folder,seed,k):
    old=json.loads(Path(f'panel_{seed}_{k}.json').read_text())
    est=Margins()
    m=Meter()
    if k:
        rows=archive(seed,min(k,512),m)
        x=[]
        for start,j,post,last,q0,q1 in rows:
            x.append((features(start,start,press(j)),q1-q0))
            x.append((features(start,post,READ),q1-q0))
        est.fit(x)
        m.add('training',updates=1)
    agent=Binding(weights(folder,seed,k),est)
    agent.meter=m
    m.tick('training')
    result=compare(seed,k,dict(binding=agent),{})
    check(len(result['cases'])==len(old['cases'])==96)
    for a,b in zip(result['cases'],old['cases']):
        check((a['i'],a['cap'],a['scores']['binding'])==(b['i'],b['cap'],b['scores']['value']))
    return dict(seed=seed,k=k,work=result['work'],practice=asdict(m.bill()),
                identical=96,scores=[z['scores']['binding'] for z in result['cases']])


if __name__=='__main__':
    for k in STAGES:
        print(json.dumps(fourth(sys.argv[1],int(sys.argv[2]),k),separators=(',',':')),flush=True)
