"""Post-export exact audit. Signed integer carry is visible only to this judge."""
from collections import deque
from lab.graph import Program,check
from lab.delayed_residual import infer, emit
from .check import trial,samples,answer
from pathlib import Path
import json

def compare(raw,weights):
    graph=Program.load(raw)
    seen=set()
    todo=deque([(graph.initial,0,())])
    while todo:
        state,carry,w=todo.popleft()
        if (state,carry) in seen:continue
        seen.add((state,carry))
        for a in range(8):
            c=carry+sum(m for j,m in enumerate(weights) if a&(1<<j))
            after,out=graph.step(state,a)
            if out!=c%2:
                check(graph.run(list(w+(a,)))!=answer(w+(a,),weights))
                return list(w+(a,)),len(seen)
            todo.append((after,c//2,w+(a,)))
    return None,len(seen)

def oracle_control(traces):
    # Give a solver the arithmetic family up front. A deliberate strong
    # domain-specific ceiling. No target coefficients or signs given.
    from itertools import product
    return [w for w in product(range(-3,4),repeat=3) if all(answer(x,w)==y for x,y in traces)]

if __name__=='__main__':
    ops=json.loads(Path('counts2/fresh/192860_parity.json').read_text())['acquired']
    for w in [(1,0,0),(1,1,0),(1,1,1),(1,-1,0),(1,2,0),(1,2,1),(1,1,-1),(1,3,0)]:
        data=list(samples(832,w,16,24))
        m,bill=infer(data,ops,8)
        raw=emit(m)
        check(infer(data,[6],8)[0]==m)
        check(oracle_control(data)==[w])
        print(json.dumps(dict(weights=w,m=m,result=compare(raw,w),cuts=[compare(emit(m,j),w) for j in range(len(m[0])-1)])),flush=True)
