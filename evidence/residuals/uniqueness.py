"""Check whether *any* other machine with the same minimum number of
states could fit the words. Certify inequivalence by a separating word.
"""
from pathlib import Path
from lab.constrained_merge import compact
from lab.merge_transducer import predict,check
from .check import samples,answer
from collections import deque
import json

def separate(a,b):
    queue=deque([(0,0,[])])
    visited=set()
    while queue:
        u,v,p=queue.popleft()
        if (u,v) in visited:continue
        visited.add((u,v))
        for x,(i,j) in enumerate(zip(a[u],b[v])):
            if i[0]!=j[0]:return p+[x]
            queue.append((i[1],j[1],p+[x]))
    return None

def identify(data,alphabet=8):
    ref,b=compact(data,alphabet)
    check(ref is not None and not b['censored'])
    count=0
    words=[]
    def accept(labels,edges,n):
        nonlocal count
        count+=1
        check(len(ref)==n)
        t=[[(labels.get((s,x),0),edges.get((s,x),0)) for x in range(alphabet)] for s in range(n)]
        def conflict():
            p=separate(ref,t)
            if p is None:return False
            check(all(predict(t,x)==y for x,y in data) and predict(t,p)!=predict(ref,p))
            words.append(dict(word=p,a=predict(ref,p),b=predict(t,p)))
            return True
        if conflict():return True
        # Vary every unobserved entry one at a time. At minimum state
        # count all states are reachable and pairwise distinguishable.
        for s in range(n):
            for x in range(alphabet):
                old=t[s][x]
                if (s,x) not in labels:
                    t[s][x]=(1,old[1])
                    if conflict():return True
                if (s,x) not in edges:
                    for dest in range(1,n):
                        t[s][x]=(old[0],dest)
                        if conflict():return True
                t[s][x]=old
        return False
    _,stat=compact(data,alphabet,len(ref),50000,accept)
    check(count>0 or stat['censored'])
    return dict(st=len(ref),nodes=stat['nodes'],leaves=count,alt=words,closed=not words and not stat['censored'],censored=bool(stat['censored']))

def main():
    for d in map(json.loads,(Path(__file__).parent/'main.jsonl').read_text().splitlines()):
        seed,w=d['seed'],d['weights']
        base=list(samples(seed,w,32,24))
        live=list(base)
        for i,p in enumerate(d['probes'],12):
            if p:
                x=p[0]+base[i][0][len(p[0]):]
                live[i]=(x,answer(x,w))
        print(json.dumps(dict(seed=seed,w=w,passive=identify(base[:16]),live=identify(live[:16]),full=identify(live)),separators=(',',':')),flush=True)

if __name__=='__main__':main()
