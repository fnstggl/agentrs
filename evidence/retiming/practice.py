"""Practice on randomly composed binary gates with single delayed consumers."""
import json
import time
import numpy as np
from lab.graph import Program
from splice import sites,splice,features

def base():
    ops=[['input'],['constant',0],['constant',1]]
    bits=[]
    for j in range(4):
        bits.append(len(ops))
        ops.append(['gather',0,[(n>>j)&1 for n in range(16)]])
    return ops,bits

def gate(ops,a,b,kind):
    v=len(ops)
    ops.extend([['compare',a,2],['select',v,b,1] if kind==0 else ['select',v,2,b]])
    return v+1

def random_graph(r):
    ops,bits=base()
    r.shuffle(bits)
    v=bits[0]
    for _ in range(int(r.integers(3,8))):
        v=gate(ops,v,int(r.choice(bits)),int(r.integers(2)))
    return Program(dict(nodes=ops,initial=[],out=v))

def learn():
    r=np.random.default_rng(45181)
    rows=[]
    for problem in range(96):
        p=random_graph(r)
        S=list(sites(p))
        # The practice source changes a single consumer. No multi-port
        # edit is a training target. Rank from observed outcomes only.
        single=[(s,a) for s,a in S if len(a)==1 and s!=0]
        env=splice(p,single[int(r.integers(len(single)))])
        tape=[((x,x),env.run((x,x))[-1]) for x in r.choice(16,8,replace=False).tolist()]
        words=r.integers(16,size=(48,3)).tolist()
        y=np.array([env.run(w)[-1] for w in words])
        original=np.array([p.run(w)[-1] for w in words])
        X=features(p,S,tape)
        gains=[]
        for e in S:
            q=splice(p,e)
            z=np.array([q.run(w)[-1] for w in words])
            gains.append(float((original!=y).mean()-(z!=y).mean()))
        rows.append(dict(problem=problem,features=X.tolist(),gains=gains))
    X=np.vstack([np.array(d['features'])-np.mean(d['features'],axis=0) for d in rows])
    y=np.concatenate([d['gains']-np.mean(d['gains']) for d in rows])
    # Compare placements within a task. Targets contain no node labels.
    coef=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@y)
    return coef.tolist(),rows

if __name__=='__main__':
    t=time.process_time()
    w,rows=learn()
    with open('practice.jsonl','w') as out:
        for d in rows:print(json.dumps(d,separators=(',',':')),file=out)
    with open('rank.json','w') as f:
        print(json.dumps(w),file=f)
    print('problems',len(rows),'prior words',len(rows)*(8+48),'proposals',sum(len(d['gains']) for d in rows),
          'process',time.process_time()-t)
    print('mean label gain',np.mean([np.mean(d['gains']) for d in rows]))
