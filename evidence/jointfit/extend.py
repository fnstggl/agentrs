"""Derive a repeated transition rule from a partial graph. Never sees held traces."""
from itertools import product
from copygraph import induce,predict,compile_copy

def sign(v):
    return (v>0)-(v<0)

def discover(g,capacity=32):
    t=g['table']
    n=len(t[0])
    if n>capacity or not 1<=capacity<=32:return
    edges=[(s,i,d) for i,row in enumerate(t) for d,s in enumerate(row) if s>=0]
    for delta in product((0,1,-1),repeat=len(t)):
        # Fix the sign convention using the first nonzero displacement.
        if next((x for x in delta if x),0)!=1:continue
        coord={0:0}
        for _ in range(n):
            before=len(coord)
            for s,i,d in edges:
                if s in coord:coord.setdefault(d,coord[s]+delta[i])
            if len(coord)==before:break
        if len(coord)!=n or len(set(coord.values()))<n:continue
        if any(coord[d]!=coord[s]+delta[i] for s,i,d in edges):continue
        sides=[sorted({sign(coord[s]) for s in row if s>=0}) for row in t]
        axis=[coord[i] for i in range(n)]
        if max(axis)-min(axis)+1!=n:continue
        directions=sorted(set(map(sign,axis))-{0})
        if not directions:continue
        while len(axis)<capacity:
            step=min(directions,key=lambda d:max(v*d for v in axis))
            axis.append(step*(1+max(v*step for v in axis)))
        table=[]
        for i,row in enumerate(t):
            new=[-1]*capacity
            if row[0]==-2:new[0]=-2
            for s,v in enumerate(axis):
                dest=v+delta[i]
                if sign(v) in sides[i] and dest in axis:
                    if new[axis.index(dest)]!=-1:break
                    new[axis.index(dest)]=s
            else:
                table.append(new)
        if len(table)!=len(t):continue
        yield dict(table=table,guard=g['guard']),dict(delta=delta,sides=sides,axis=axis)

def learn(rows,capacity=32):
    g,_=induce(rows)
    rejects=0
    for h,r in discover(g,capacity):
        if all(predict(h,w)==list(y) for w,y in rows):
            compile_copy(h,list(range(25)))
            return h,r,rejects
        rejects+=1
    return g,None,rejects

def pad(g):
    return dict(table=[t+[-1]*(32-len(t)) for t in g['table']],guard=g['guard'])
