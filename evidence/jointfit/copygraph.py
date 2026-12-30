"""Induce data transport from anonymous, uniquely tagged traces. No API imports."""
from collections import defaultdict
from itertools import product
from lab.graph import Program

def decode(rows):
    new,guard,loops=set(),set(),set()
    for w,y in rows:
        if len(w)!=len(y) or len(w)>24: raise ValueError("receipt")
        last={}
        prev=0
        path=[]
        for j,(a,x) in enumerate(zip(w,y)):
            if a not in range(3) or x not in range(j+2): raise ValueError("vocabulary")
            if x and x==prev:
                guard.add(a)
                continue
            if x==j+1: new.add(a)
            path.append(a)
            if x:
                if x in last: loops.add(tuple(path[last[x]:]))
                elif x!=j+1: raise ValueError("unseen birth")
                last[x]=len(path)
            prev=x
    if new&guard: raise ValueError("unstable command")
    return sorted(new),sorted(guard),sorted(loops)

def merge(loops,reverse=True):
    # Allocate new hidden cells along each observed return path. Only
    # identify locations when required by a common source or destination.
    parent=[0]
    edges=[]
    for loop in loops:
        q=0
        for j,a in enumerate(loop):
            t=0 if j+1==len(loop) else len(parent)
            if t:parent.append(t)
            edges.append((q,a,t))
            q=t
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    rounds=0
    while True:
        d={}
        changed=False
        rounds+=1
        for q,a,t in edges:
            for k in range(1+int(reverse)):
                u,v=(q,t) if not k else (t,q)
                key=(k,root(u),a)
                other=root(d.setdefault(key,v))
                v=root(v)
                if v!=other:
                    parent[max(v,other)]=min(v,other)
                    changed=True
        if not changed:break
    names={0:0}
    def idof(i):
        r=root(i)
        return names.setdefault(r,len(names))
    rows=sorted(set((idof(q),a,idof(t)) for q,a,t in edges))
    if any(root(i)==0 for i in range(1,len(parent))): raise ValueError("false return")
    return len(names),rows,[len(parent),len(edges),rounds]

def induce(rows,reverse=True):
    new,guard,loops=decode(rows)
    n,edges,cost=merge(loops,reverse)
    # -1 = missing token, -2 = fresh input. If reverse constraints
    # are disabled, tie-break by first source cell, recording conflicts.
    table=[[-1]*n for _ in range(3)]
    rejected=0
    for q,a,t in edges:
        if table[a][t]!=-1:
            rejected+=1
            continue
        table[a][t]=q
    for a in new:
        if table[a][0]!=-1:raise ValueError("overwrite")
        table[a][0]=-2
    return dict(table=table,guard=guard),dict(loops=loops,cost=cost,rejected=rejected)

def predict(g,w):
    cells=[0]*len(g['table'][0])
    y=[]
    for i,a in enumerate(w):
        r=cells+[i+1,0]
        after=[r[s] for s in g['table'][a]]
        if after[0] or a not in g['guard']:cells=after
        y.append(cells[0])
    return y

def compile_copy(g,head):
    table=g['table']
    n=len(table[0])
    nodes=[]
    def add(*x):
        nodes.append(list(x))
        return len(nodes)-1
    token=add('input')
    cmd=add('gather',token,[j//25 for j in range(75)])
    fresh=add('gather',token,[j%25 for j in range(75)])
    zero=add('constant',0)
    r=[add('read',j) for j in range(n)]+[fresh,zero]
    cond=[add('compare',cmd,add('constant',j)) for j in range(2)]
    guard={a:add('compare',r[table[a][0]],zero) for a in g['guard']}
    for i in range(n):
        v=[r[t[i]] for t in table]
        for a,test in guard.items():
            if v[a]!=r[i]:v[a]=add('select',test,r[i],v[a])
        out=v[2]
        for j in (1,0):
            if v[j]!=out:out=add('select',cond[j],v[j],out)
        add('write',i,out)
        if not i:visible=out
    return Program(dict(initial=[0]*n,nodes=nodes,out=add('gather',visible,head)))

def refit(graph,rows):
    code=compile_copy(graph,list(range(25)))
    counts=[[0]*4 for _ in range(25)]
    for w,y,color in rows:
        for u,c in zip(code.run([a*25+i+1 for i,a in enumerate(w)]),color,strict=True):
            counts[u][c]+=1
    return compile_copy(graph,[c.index(max(c)) for c in counts])

def stimuli(rows):
    # Generalize each observed displacement/return to longer excursions.
    # Candidate experiments manipulate the enclosing prefix and repetition,
    # never the external system. Predict from hypothetical expanded circuits.
    new,guard,loops=decode(rows)
    old=set(tuple(w) for w,y in rows)
    for a in new:
        for b in range(3):
            if a==b:continue
            for d in [2,3,4,6,8,12]:
                for w in [(a,)*d+(b,)*d]:
                    if w not in old:yield w
                for c in range(3):
                    if c in (a,b):continue
                    for j in sorted({1,d-1}):
                        w=(a,)*d+(b,)*j+(c,)*j+(b,)*d
                        if len(w)<=24 and w not in old:yield w

def conjure(rows):
    new,guard,loops=decode(rows)
    bank=[]
    # Longer paths may be justified by an earlier loop, but do not
    # enter the inductive graph until a real measurement supports them.
    short=[s for s in loops if len(s)==2]
    groups=[]
    for i,j in short:
        groups.append([(i,)*d+(j,)*d for d in range(2,12)])
    for i,j in short:
        for a,b in short:
            if j==a and b!=i:
                groups.append([(i,)*d+(a,b)+(j,)*d for d in range(2,11)])
    for selected in [[],*[[g] for g in groups],groups]:
        trial=sorted(set(loops).union(*selected))
        try:n,edges,_=merge(trial)
        except ValueError:continue
        if n>32:continue
        t=[[-1]*n for _ in range(3)]
        for q,a,s in edges:t[a][s]=q
        for a in new:t[a][0]=-2
        for flags in [guard,sorted(set(range(3))-set(new)),[]]:
            g=dict(table=t,guard=flags)
            if g not in bank and all(predict(g,w)==list(y) for w,y in rows):
                bank.append(g)
    return bank

def choose(rows):
    bank=conjure(rows)
    if not bank:bank=[induce(rows)[0]]
    def score(w):
        ys=[tuple(predict(g,w)) for g in bank]
        dissent=sum(len(set(c))-1 for c in zip(*ys))
        unseen=sum(sum(a!=0 and a<j and j-a>1 for j,a in enumerate(y,1)) for y in set(ys))
        return (dissent,unseen,-len(w)),w,ys
    offers=sorted(set(stimuli(rows)))
    if not offers:raise ValueError("no offers")
    value,w,ys=max(map(score,offers))
    return dict(w=w,value=value,forecasts=ys,bank=bank,tried=len(offers))
