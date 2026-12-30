"""Fresh process receiving only byte strings, purchased data and held test words."""
import json
import sys
from time import process_time
import numpy as np
from lab.graph import Program,check
from lab.integer_batch import run
from work.route import digest


def grade(raw,rows,goals,cache):
    vm=Program.load(raw)
    check(vm.dump()==raw)
    sig=digest(raw.encode())
    a,b,y=rows[0]
    check(a==b and y in (0,1) and len(rows) in (16,32))
    head=1-y
    if sig not in cache:
        x=[w for w,_ in goals]
        check(len(x)==1024 and all(len(w)==22 for w in x))
        v=run(vm,x)
        for i in [0,511,512,1023]:
            check(np.array_equal(v[i],vm.run(x[i])))
        check(np.isin(v[:,-1],[0,1]).all())
        cache[sig]=v[:,-1].astype(np.uint8)
    out=cache[sig]^head
    exact=out==[t for _,t in goals]
    return dict(hash=sig,head=head,bytes=len(raw),nodes=len(vm.ops),cells=len(vm.initial),
                iid=int(sum(exact[:512])),equal=int(sum(exact[512:])),pred=digest(out.tobytes()))


def main():
    t=process_time()
    raw,cases,goals=json.load(sys.stdin)
    cache={}
    scored={b:{k:grade(raw[i],rows,goals,cache) for k,i in axes.items()}
            for b,(rows,axes) in cases.items()}
    print(json.dumps([scored,dict(programs=len(cache),fits=sum(map(len,scored.values())),
          frames=len(cache)*sum(len(x) for x,y in goals),cpu=process_time()-t)]))


if __name__=='__main__':
    main()
