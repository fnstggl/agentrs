"""Probe a missing dependency at a reachable context, no oracle or model identity."""
from collections import deque
from .delayed_residual import emit
from .graph import Program,check

def unobserved(model,data):
    tables,g=model
    width=len(tables[0])
    depth=len(tables)-1
    vm=Program.load(emit(model))
    visited=set()
    def key(state,x):
        return x+width*sum(b<<j for j,b in enumerate(state))
    for w,y in data:
        state=vm.initial
        for i,x in enumerate(w):
            # The terminal update becomes observable only d ticks later.
            if i+depth<len(w):visited.add(key(state,x))
            state,z=vm.step(state,x)
            check(y[i]==z)
    seen=set()
    todo=deque([(vm.initial,[])])
    while todo:
        state,p=todo.popleft()
        if state in seen:continue
        seen.add(state)
        for x in range(width):
            i=key(state,x)
            if i not in visited:
                change=list(tables[-1])
                change[i]=1-change[i]
                alt=tables[:-1]+[tuple(change)],g
                w=p+[x]+[0]*depth
                other=Program.load(emit(alt))
                check(all(other.run(a)==b for a,b in data))
                predictions=[vm.run(w),other.run(w)]
                check(predictions[0]!=predictions[1])
                return w,predictions,i,alt
            after,_=vm.step(state,x)
            todo.append((after,p+[x]))
    return None
