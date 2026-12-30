"""Cold solver. Branch on the destination of an unresolved transition,
restricting destinations by all observed continuations. No bit decomposition.
"""
from collections import Counter
from .merge_transducer import prefix,predict,check

def compact(data,alphabet,max_states=6,limit=20000,on_complete=None):
    graph=prefix(data)
    w=Counter(prefixes=len(graph))
    incompatible=set()
    # Two observed prefixes can never coincide if a shared suffix
    # produces differing outputs, even when the suffix is several ticks long.
    def different(a,b):
        if a==b:return False
        if a>b:a,b=b,a
        if (a,b) in incompatible:return True
        for x,(u,i) in graph[a].items():
            if x in graph[b]:
                v,j=graph[b][x]
                if u!=v or different(i,j):
                    incompatible.add((a,b))
                    return True
        return False
    def solve(edges,n,capacity):
        if w['nodes']>=limit:
            w['censored']=1
            return None
        w['nodes']+=1
        states=[[] for _ in range(n)]
        wait={}
        labels={}
        stack=[(0,0)]
        while stack:
            s,i=stack.pop()
            if not graph[i]:continue
            states[s].append(i)
            for a,(y,j) in graph[i].items():
                w['rows']+=1
                key=s,a
                if labels.setdefault(key,y)!=y:return None
                if key in edges:stack.append((edges[key],j))
                elif graph[j]:wait.setdefault(key,[]).append(j)
        if not wait:
            if on_complete:
                if not on_complete(labels,edges,n):return None
            return [[(labels.get((i,a),0),edges.get((i,a),0)) for a in range(alphabet)] for i in range(n)]
        best=None
        for key,group in wait.items():
            for ix,i in enumerate(group):
                if any(different(i,b) for b in group[:ix]):return None
            options=[s for s,bucket in enumerate(states) if not any(different(a,b) for a in group for b in bucket)]
            if n<capacity:options.append(n)
            if not options:return None
            cand=(len(options),-len(group),key,options)
            if best is None or cand<best:best=cand
        _,_,key,options=best
        for s in options:
            result=solve({**edges,key:s},max(n,s+1),capacity)
            if result is not None:return result
            if w['censored']:break
        return None
    for n in ([max_states] if on_complete else range(1,max_states+1)):
        w['capacity']=n
        table=solve({},1,n)
        if table:
            check(all(predict(table,x)==y for x,y in data))
            return table,w
        if w['censored'] or on_complete:break
    return None,w
