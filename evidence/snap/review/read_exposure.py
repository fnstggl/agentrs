"""Independent collision witnesses, true arm exposure and feature ceilings."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
import numpy as np
if __package__:
    from .read_world import HERE,D01,archive,eligible,goals,require,scalar,sha,signal,world
    from .read_machine import lower,Machine
    from .read_focus import automaton,capture,separate
else:
    from read_world import HERE,D01,archive,eligible,goals,require,scalar,sha,signal,world
    from read_machine import lower,Machine
    from read_focus import automaton,capture,separate


def upper(f,y):
    index=2*np.ravel(f)+np.ravel(y)
    size=2*(int(index.max())//2+1)
    counts=np.bincount(index,minlength=size).reshape(-1,2)
    return float(counts.max(1).sum()/len(index))


def run(root):
    rows=[]
    cases={}
    results=defaultdict(list)
    for t in archive(root,'exposure'):
        require(eligible(t['cost']) and t['sentinel']==0)
        require(t['n']==[math.ceil(2*math.log(2*50000/.05)/(d*d))for d in (1/24,.02,.01)])
        g,k=t['g'],t['k']
        s,bit=world(g,k)
        x=np.vstack(goals(g))
        y=signal(s,x)[0]^bit
        ceiling=upper(x,y)
        require(t['point_ceiling']==ceiling)
        cases_s=dict(old=D01,truth=s)
        if k in ('Nearest','Capture'):
            a,b=t['collision']
            require(scalar(D01,[a])==scalar(D01,[b]) and scalar(s,[a])!=scalar(s,[b]))
        else:
            require(t['collision'] is None)
        if k=='Capture':
            cases_s['instant']=[0,0,s[2]]
            test=t['probe']
            pair=test['pair']
            require(len(pair)==2 and len(pair[0])==len(pair[1])==4 and pair[0][1:]==pair[1][1:])
            require([scalar(s,w)for w in pair]==test['actual'])
            require([scalar(cases_s['instant'],w)for w in pair]==test['instant'])
            require(test['actual'][0][1]!=test['actual'][1][1] and test['instant'][0][1]==test['instant'][1][1])
            positions=automaton(s)[0][0]
            require({str(j):int(np.flatnonzero(positions==j)[0])for j in range(8)}==test['reachable'])
            record=capture(s)
            record['shortest']=separate(s,cases_s['instant'])
            require(1<=len(record['shortest'])<=2)
            record['point']=ceiling
            cases[g]=record
            results[k+' point'].append(ceiling)
        else:
            require(t['probe'] is None and ceiling==1.)
        require(cases_s.keys()==t['graphs'].keys())
        for name,m in cases_s.items():
            vm=Machine(lower(m))
            vm.proof(m)
            z=signal(m,x)[0]
            cap=upper(z,y)
            data=vm.metadata.copy()
            data['artifact']=data.pop('sha')
            require(dict(data,upper=cap)==t['graphs'][name])
            results[k+' '+name].append(cap)
            rows.append([g,k,name,vm.metadata['sha'],cap])
    return dict(sha=sha(rows),graphs=len(rows),witnesses=cases,
         mean={k:math.fsum(v)/len(v)for k,v in results.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(run(p.parse_args().root),sort_keys=True,separators=(',',':')))
