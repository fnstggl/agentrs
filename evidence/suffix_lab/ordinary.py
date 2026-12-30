"""Real measurement on anonymous traces plus a privileged integer-family solver."""
import json
from itertools import permutations
from time import process_time_ns
from .world import oracle,sample,menu,arithmetic,KINDS
from .grade import grade
from lab.merge_transducer import learn,predict

FIX=[[(j&1,0) for j in range(4)]]

def exact(data):
    # Only the specialist gets the full arithmetic schema.
    steps=0
    live=[]
    for p,q in menu():
        for key in permutations(range(4)):
            for w,y in data:
                steps+=len(w)
                if arithmetic(w,p,q,key)!=y:break
            else:live.append((p,q,key))
    p,q,key=live[0]
    graph=[[((s+p*(c&1)+q*(c>>1))%2,(s+p*(c&1)+q*(c>>1))//2) for c in key]
           for s in range(p+q)]
    assert all(tuple(predict(graph,w))==y for w,y in data)
    return graph,dict(steps=steps,consistent=len(live),tried=24*len(menu()))

def measure(seed,kind):
    run=oracle(seed,kind)
    data=[(w,run(w)) for w in sample(seed)]
    records={}
    for n in (8,16,32):
        t=process_time_ns()
        q,b=learn(data[:n],4)
        log=dict(states=len(q),work=b,cpu_ns=process_time_ns()-t)
        graphs=dict(fixed=FIX,ordinary=q)
        if n==32:graphs['lock']=records[16]['graphs']['ordinary']
        if kind=='integer':
            t=process_time_ns()
            graphs['given'],log['specialist']=exact(data[:n])
            log['specialist']['cpu_ns']=process_time_ns()-t
        records[n]=dict(graphs=graphs,bill=log)
    W=sample(seed,36,128,'held')
    truth=[run(w) for w in W]
    for n,r in records.items():
        r['scores']=grade(r['graphs'],data[:n],W,truth)
    return dict(seed=seed,kind=kind,paid=data,records=records)

if __name__=='__main__':
    for seed in range(3100,3108):
        for kind in KINDS:
            print(json.dumps(measure(seed,kind),separators=(',',':')),flush=True)
