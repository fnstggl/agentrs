"""Learn the relative value of each offered intervention using only practice.
No labels from the new histories and no action index as a feature.
"""
import json
import numpy as np
from pathlib import Path

def get(n=24):
    records=[json.loads(s) for i in range(n) for s in Path(f'vp_{i}.jsonl').read_text().splitlines()]
    assert [r['id'] for r in records]==list(range(9100,9100+4*n))
    return records

def features(records):
    stack=[]
    for r in records:
        for q in r['data']:
            options=q['rows']
            x=np.array([v['x'] for v in options])
            x-=x.mean(0)
            now=np.array([v['now'] for v in options])
            later=np.array([v['later'] for v in options])
            target=np.c_[np.log(.004+now),np.log(.004+later),np.sqrt(now),np.sqrt(later)]
            target=target.mean(0)-target
            stack.append((x,target))
    return stack

def train(stack):
    x=np.vstack([a for a,b in stack])
    y=np.vstack([b for a,b in stack])
    scale=x.std(0).clip(.01)
    result={}
    for name,cols in [('linear',np.arange(x.shape[1])),('blind',np.arange(5))]:
        z=x[:,cols]/scale[cols]
        w=np.linalg.solve(z.T@z+np.eye(z.shape[1])*len(z)*.03,z.T@y)/scale[cols,None]
        result[name]=(w[:,0]+w[:,1]).tolist()
        if name=='blind':result['blindNow']=w[:,0].tolist()
        if name=='linear':
            result['immediate']=w[:,0].tolist()
            result['persistent']=w[:,1].tolist()
            result['root']=(w[:,2]+w[:,3]).tolist()
    return result

if __name__=='__main__':
    rows=get()
    stack=features(rows)
    print(json.dumps(dict(full=train(stack),early=train(stack[:24*16]),
        states=len(stack),forks=sum(len(x) for x,y in stack),
        targets=sum(1 for x,y in stack if np.ptp(y[:,1])>1e-9),
        seconds=sum(r['ms'] for r in rows)/1000),indent=1))
