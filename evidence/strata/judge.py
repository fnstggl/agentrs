"""Execute a single fixed graph and a genuinely fresh polarity fit per arm."""
import sys
import json
from time import process_time
import numpy as np
from lab.integer_batch import run
from lab.graph import Program,check
from work.route import digest


def grade(raw,rows,words,y,cache):
    check(rows[0][0]==[192]*32 and rows[0][1] in (0,64))
    flip=int(rows[0][1]==64)
    if raw is None:
        return dict(hash=None,head=flip,missing=True,iid=[0,48*512],smooth=[0,48*512])
    p=Program.load(raw)
    check(p.dump()==raw)
    key=digest(raw.encode())
    if key not in cache:
        v=run(p,words)
        for j in (0,511,512,1023):
            check(p.run(words[j])==v[j].tolist())
        last=v[:,-1]
        check(last.min()>=0 and last.max()<=48)
        cache[key]=last
    out=64-cache[key] if flip else cache[key]
    gap=np.abs(out-y)
    def counts(e):
        return [int((e==0).sum()),int(e.sum())]
    return dict(hash=key,head=flip,size=len(raw),nodes=len(p.ops),cells=len(p.initial),
              pred=digest(out.astype('u1').tobytes()),iid=counts(gap[:512]),smooth=counts(gap[512:]))


def main():
    start=process_time()
    codes,orders,goals=json.load(sys.stdin)
    words,y=zip(*goals)
    check(len(words)==1024 and all(len(q)==48 for q in words))
    y=np.asarray(y)
    cache={}
    scores={b:{method:grade(codes[i] if i is not None else None,rows,words,y,cache) for method,i in keys.items()}
            for b,(rows,keys) in orders.items()}
    print(json.dumps([scores,dict(programs=len(cache),frames=len(cache)*1024*48,
                fits=sum(map(len,scores.values())),cpu=process_time()-start)]))


if __name__=='__main__':
    main()
