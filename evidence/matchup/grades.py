"""Score all prefixes cold, retaining only pure D01 outputs inside one scoring batch."""
import sys
import json
from time import process_time
import numpy as np
from lab.graph import Program,check
from lab.integer_batch import run
from work.route import digest


def assess(raw,rows,goals,cache):
    p=Program.load(raw)
    check(p.dump()==raw)
    key=digest(raw.encode())
    head=0
    if rows:
        a,b,y=rows[0]
        check(a==b and y in (0,1))
        head=1-y
    x,t=goals
    if key not in cache:
        v=run(p,x)
        for i in (0,511,512,1023):
            check(np.array_equal(p.run(x[i]),v[i]))
        check(np.isin(v[:,-1],[0,1]).all())
        cache[key]=v[:,-1].astype(np.uint8)
    outputs=cache[key]^head
    hit=outputs==t
    return dict(hash=key,head=head,bytes=len(raw),nodes=len(p.ops),cells=len(p.initial),
           iid=int(hit[:512].sum()),equal=int(hit[512:].sum()),pred=digest(outputs.tobytes()))


def main():
    t=process_time()
    raw,arms,goals=json.load(sys.stdin)
    x,y=zip(*goals)
    check(len(x)==1024 and all(len(w)==22 for w in x))
    cache={}
    scores={k:{a:assess(raw[i],rows,(x,y),cache) for a,i in keys.items()}
            for k,(rows,keys) in arms.items()}
    print(json.dumps([scores,dict(programs=len(cache),fits=sum(len(v) for v in scores.values()),
                frames=len(cache)*22*1024,cpu=process_time()-t)]))


if __name__=='__main__':
    main()
