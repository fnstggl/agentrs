"""A metric over generated coordinates. No task or source names."""
import json
from dataclasses import dataclass
import numpy as np
from lab.graph import Program

def ops():
    x,y=np.indices((31,31))
    return np.stack([(x+y+1)//2,(x-y+31)//2,np.abs(x-y),np.maximum(x,y),
                     np.minimum(x,y),(x*y+15)//30]).astype(np.int64)
OPS=ops()
_COST=(np.arange(31)[:,None]-np.arange(31))**2
COST=(_COST+8)//16

@dataclass(frozen=True)
class Code:
    terms:tuple
    use:tuple
    def serial(self):return [self.terms,self.use]

def original(d):return Code((),tuple(range(d)))

def compact(d,nodes,active):
    # Retain only the executable part, with canonical intermediate references.
    bind={i:i for i in range(d)}
    graph=[]
    used=set(active)
    for k in range(len(nodes)-1,-1,-1):
        if k+d in used:used.update(nodes[k][1:])
    for j,(kind,a,b) in enumerate(nodes):
        if d+j not in used:continue
        a,b=bind[a],bind[b]
        if kind!=1 and a>b:a,b=b,a
        item=(kind,a,b)
        if item not in graph:graph.append(item)
        bind[j+d]=graph.index(item)+d
    return Code(tuple(graph),tuple(sorted(set(bind[i] for i in active))))

def mutate(code,d,rng):
    nodes=list(code.terms)
    active=list(code.use)
    n=d+len(nodes)
    r=rng.random()
    if r<.14 and len(active)>1:
        active.pop(rng.randrange(len(active)))
    elif r<.26:
        active.append(rng.randrange(n))
    elif r<.43 and nodes:
        i=rng.randrange(len(nodes))
        op,a,b=nodes[i]
        if rng.random()<.5:op=rng.randrange(len(OPS))
        else:b=rng.randrange(d+i)
        nodes[i]=(op,a,b)
    else:
        a=rng.choice(active)
        b=rng.randrange(n-1)
        b+=b>=a
        nodes.append((rng.randrange(len(OPS)),a,b))
        if len(active)>=18 or rng.random()<.38:active.remove(a)
        active.append(n)
    out=compact(d,nodes,active)
    if out==code or len(out.terms)>9 or len(out.use)>18:return None
    return out

def embed(c,x):
    cols=list(x.T)
    for op,a,b in c.terms:cols.append(OPS[op,cols[a],cols[b]])
    return np.array([cols[i] for i in c.use]).T

def geometry(z,idx,y):
    # Labels impose equality groups, never stored class names. Each group
    # contributes one coordinate-wise center. No unlabeled test rows.
    center=[]
    for c in np.unique(y):
        center.append(tuple(np.rint(z[idx[y==c]].mean(0)).astype(int).tolist()))
    center.sort()
    while len(center)<3:center.append(center[-1])
    return np.array(center)

def distance(z,centers):
    return COST[z[:,None,:],centers[None,:,:]].sum(2)

def head(slots,idx,y):
    return np.bincount(slots[idx]*3+y,minlength=9).reshape(3,3).argmax(1)

def apply(g,x):
    expr=Code(*g['code'])
    return distance(embed(expr,x),np.array(g['centers'])).argmin(1)

def compile_graph(g,labels=None):
    d=g['d']
    code=Code(*g['code'])
    nodes=[]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    token=add('input')
    cells=[]
    # Token at step i has field i and one value. Other fields get a zero.
    for j in range(d):
        a=add('gather',token,[t%31 if t//31==j else 0 for t in range(d*31)])
        cells.append(add('combine',add('read',j),a))
        add('write',j,cells[-1])
    for op,i,j in code.terms:
        a=add('combine',add('affine',cells[i],31,0),cells[j])
        cells.append(add('gather',a,OPS[op].ravel().tolist()))
    scores=[]
    for center in g['centers']:
        assert len(center)==len(code.use)
        s=None
        for j,v in zip(code.use,center):
            dist=add('gather',cells[j],COST[:,v].tolist())
            s=dist if s is None else add('combine',s,dist)
        scores.append(s)
    k=int(COST.max())*len(code.use)
    one=add('constant',1)
    def le(a,b):
        delta=add('combine',a,add('affine',b,-1,k))
        return add('compare',add('gather',delta,[1]*(k+1)+[0]*k),one)
    first=le(scores[0],scores[1])
    best=add('select',first,scores[0],scores[1])
    out=add('select',le(best,scores[2]),add('select',first,add('constant',0),one),add('constant',2))
    if labels is not None:out=add('gather',out,list(map(int,labels)))
    return Program(dict(initial=[0]*d,nodes=nodes,out=out))

def words(x):return (x+31*np.arange(x.shape[1])).tolist()

def export(c,z,idx,y,d):
    return dict(d=d,code=c.serial(),centers=geometry(z,idx,y).tolist())

def splice(c,d,rng,motif):
    # Compose a new two-node production on three active coordinates.
    if len(c.use)<3 or len(c.terms)>7:return None
    first,second,order=motif
    a,b,e=rng.sample(c.use,3)
    n=d+len(c.terms)
    last=(second,n,e) if order else (second,e,n)
    use=list(c.use)
    if len(use)>=18 or rng.random()<.5:use.remove(e)
    return compact(d,list(c.terms)+[(first,a,b),last],use+[n+1])
