"""Pure D01 scoring process. Inputs are public rows, frozen code and test words."""
import json
import sys
from time import process_time
import numpy as np
from lab.graph import check,Program
from lab.integer_batch import run
from work.route import digest


def score(values,targets):
    delta=np.abs(values.astype(np.int16)-targets)
    return [int((delta==0).all(1).sum()),int((delta==0).sum()),int(delta.sum())]


def assess(raw,rows,words,targets,cache):
    zero=[0]*8
    a,b,v=rows[0]
    check(a==b==zero and v in (zero,[7]*8))
    head=int(v!=zero)
    if raw is None:
        # No artifact incurs the worst per-lane absolute error and no hits.
        return dict(missing=True,head=head,hash=None,pred=None,iid=[0,0,28672],ties=[0,0,28672])
    p=Program.load(raw)
    check(p.dump()==raw)
    key=digest(raw.encode())
    if key not in cache:
        outputs=run(p,words)
        for i in (0,511,512,1023):
            check(np.array_equal(p.run(words[i]),outputs[i]))
        final=outputs[:,-8:]
        check(final.min()>=0 and final.max()<=7)
        cache[key]=final.astype(np.uint8)
    y=7-cache[key] if head else cache[key]
    return dict(hash=key,pred=digest(y.tobytes()),head=head,bytes=len(raw),nodes=len(p.ops),
                cells=len(p.initial),iid=score(y[:512],targets[:512]),ties=score(y[512:],targets[512:]))


def main():
    tick=process_time()
    raw,cases,goals=json.load(sys.stdin)
    words,y=zip(*goals)
    targets=np.asarray(y,dtype=np.int16)
    check(targets.shape==(1024,8) and all(len(w)==43 for w in words))
    cache={}
    scores={b:{a:assess(raw[i] if i is not None else None,rows,words,targets,cache)
                  for a,i in keys.items()} for b,(rows,keys) in cases.items()}
    print(json.dumps([scores,dict(programs=len(cache),fits=sum(len(s) for s in scores.values()),
                 frames=len(cache)*43*1024,cpu=process_time()-tick)]))


if __name__=='__main__':
    main()
