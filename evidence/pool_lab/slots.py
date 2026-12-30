"""Discover a register transition program with no eviction or routing primitive."""
from itertools import permutations,product
from collections import deque
from hashlib import sha256
import json
import numpy as np
from lab.graph import Program,check

def digest(obj):
    return sha256(json.dumps(obj,separators=(',',':'),sort_keys=True).encode()).hexdigest()

def patterns(n,word=()):
    if word:
        yield word
    if len(word)<n:
        for i in range(min(4,2+max(word,default=-1))):
            yield from patterns(n,word+(i,))

def programs(k):
    # Row 0 is the miss case. Other rows respond to equality in slot j.
    hits=list(permutations(range(k)))
    return list(product(permutations(range(k+1),k),*([hits]*k)))

def run_many(laws,words):
    """All candidate forecasts, reusing prefix states. No observations."""
    N,_,k=laws.shape
    idx=np.arange(N)
    found={}
    states={():np.full((N,k),-1,dtype=np.int8)}
    for w in words:
        x=w[-1]
        s=states[w[:-1]]
        hits=(s==x)
        y=hits.any(1)
        found[w]=y
        case=np.where(y,1+hits.argmax(1),0)
        full=np.column_stack((s,np.full(N,x,dtype=np.int8)))
        states[w]=full[idx[:,None],laws[idx,case]]
    return np.stack(list(found.values()),axis=1)

def discover(ask,k=3):
    words=list(patterns(6))
    options=programs(k)
    values=run_many(np.array(options,dtype=np.int8),words)
    left=np.arange(len(options))
    receipts=[]
    while len(receipts)<32:
        votes=values[left].sum(0)
        score=np.minimum(votes,len(left)-votes)
        if not score.max():
            break
        i=min(np.flatnonzero(score==score.max()),key=lambda j:len(words[j]))
        receipt=dict(word=words[i],live=len(left),ones=int(votes[i]),state=digest(left.tolist()))
        y=ask(words[i])
        left=left[values[left,i]==y]
        receipts.append(dict(receipt,y=y))
        check(len(left)>0)
    # Challenge unanimity on the finite menu before treating it as evidence.
    while len(receipts)<32:
        base=options[left[0]]
        word=next((w for j in left if (w:=separate(base,options[j]))),None)
        if word is None:break
        def predict(law):
            s=(-1,)*k
            for x in word:
                s,y=advance(law,s,x)
            return y
        pred=np.array([predict(options[i]) for i in left])
        receipt=dict(word=word,live=len(left),ones=int(pred.sum()),state=digest(left.tolist()))
        y=ask(word)
        left=left[pred==y]
        receipts.append(dict(receipt,y=y,outside=True))
        check(len(left)>0)
    check(all(separate(options[left[0]],options[j]) is None for j in left))
    return options[left[0]],dict(receipts=receipts,remains=len(left),tested=len(options),
        transition_steps=len(words)*len(options),candidates=[options[i] for i in left])

def advance(law,s,x):
    hit=x in s
    sources=law[s.index(x)+1 if hit else 0]
    return tuple((s+(x,))[j] for j in sources),int(hit)

def separate(left,right):
    """Exact equivalence for equality/copy registers, up to bijective renaming.
    One representative per live token and a fresh one suffice at each step."""
    seen=set()
    todo=deque([((-1,)*len(left[0]),(-1,)*len(right[0]),())])
    while todo:
        a,b,path=todo.popleft()
        m={-1:-1}
        canon=tuple(m.setdefault(x,len(m)-1) for x in a+b)
        if canon in seen:continue
        seen.add(canon)
        for x in list(m)[1:]+[1+max(a+b)]:
            s,y=advance(left,a,x)
            t,z=advance(right,b,x)
            if y!=z:return path+(x,)
            todo.append((s,t,path+(x,)))
    return None

def normalize(p):
    return tuple(sorted(set(p),key=p.index).index(x) for x in p)

def emit(law,layout,alias):
    """Compile an arbitrary partition plus local transfer matrix to D01.
    No lookup by trace. Only sensor projection uses a table."""
    group=normalize(tuple(layout))
    k=len(law[0])
    nodes=[]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x=add('input')
    key=add('gather',x,[i%64 for i in range(512)]) if alias else x
    addr=add('gather',x,[group[i//64] for i in range(512)])
    zero=add('constant',0)
    one=add('constant',1)
    out=zero
    for g in range(max(group)+1):
        active=add('compare',addr,add('constant',g))
        s=[add('read',g*k+j) for j in range(k)]+[key]
        cond=[add('compare',v,key) for v in s[:-1]]
        bit=zero
        for test in cond:
            bit=add('select',test,one,bit)
        out=add('select',active,bit,out)
        for j in range(k):
            f=s[law[0][j]]
            for i in reversed(range(k)):
                if f!=s[law[i+1][j]]:
                    f=add('select',cond[i],s[law[i+1][j]],f)
            add('write',g*k+j,add('select',active,f,s[j]))
    return Program(dict(initial=[-1]*((max(group)+1)*k),nodes=nodes,out=out)).dump()
