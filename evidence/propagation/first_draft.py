"""Factor departures from additivity into a learned signed event state.
The compiler receives only the inferred state values and new output coefficients.
"""
from .graph import Program,check
from .propagate import Editor,pulse,emit,refit
from math import gcd
from functools import reduce
import numpy as np

PAIRS=tuple((i,j) for i in (1,2,3) for j in (1,2,3))

def pivot(d):
    return next((x for x,v in d.items() if v),None)

def recover(d):
    # Complete missing entries only from measured rectangles, never guess the type.
    q=dict(d)
    for i,j in PAIRS:
        if (i,j) in d:
            continue
        values={d[i,b]*d[a,j]//v for (a,b),v in d.items() if v and
                (i,b) in d and (a,j) in d and d[i,b]*d[a,j]%v==0}
        if len(values)==1:
            q[i,j]=values.pop()
    for j in (1,2,3):
        col=[q.get((i,j),0) for i in (1,2,3)]
        scale=reduce(gcd,col)
        if not scale:
            continue
        if next(v for v in col if v)<0:
            scale=-scale
        return tuple(x//scale for x in col)
    return ()

def forecast(d,x):
    i,j=x
    # A fresh isolated event, a constant gate and all measured rank-one completions.
    plans=[0]
    plans.extend(v for (a,b),v in d.items() if b==j)
    plans.extend(d[i,b]*d[a,j]/v for (a,b),v in d.items()
                 if v and (i,b) in d and (a,j) in d)
    return plans

def next_pair(d):
    # A measured nonzero entry opens an informative cross through that pivot.
    p=pivot(d)
    def key(x):
        i,j=x
        if p:
            a,b=p
            return (int(j==b),int(i==a),len(set(forecast(d,x))))
        return (sum(i!=a and j!=b for a,b in d),sum(i!=a for a,b in d))
    return max((x for x in PAIRS if x not in d),key=key)

def order(r):
    return tuple((i+1,((i+k)%3)+1) for k in range(3) for i in range(3)) if not r else r

def acquire(ask,schedule=None):
    e=Editor()
    rows=[((),ask(()))]
    trace=[]
    for t in range(7):
        i=t%3
        w=pulse(i+1,t//3)
        v=ask(w)
        e.hear(i,v)
        rows.append((w,v))
    flat=all(len(set(r))==1 for r in e.rows)
    fixed=order(schedule)
    d={}
    for t in range(8):
        if flat or t==0:
            x=next_pair(d) if schedule is None else fixed[t]
            baseline=e.rows[x[0]-1][1]+e.rows[x[1]-1][0]
            trace.append(dict(word=x,before=[baseline+c for c in forecast(d,x)],
                              state=recover(d)))
            y=ask(x)
            rows.append((x,y))
            d[x]=y-baseline
        else:
            i,event=e.choose(schedule is not None)
            x=pulse(i+1,len(e.rows[i]))
            trace.append(dict(word=x,before=[v for a,v in event['rivals']],state=None))
            y=ask(x)
            rows.append((x,y))
            e.hear(i,y)
    structure=('context',recover(d)) if flat else ('time',e.lock())
    return structure,rows,trace

def batch(rows):
    # Cold reader. Rebuild all temporal equations and joint effects from raw words.
    from .propagation_trial import direct
    solo=[(w,y) for w,y in rows if sum(c>0 for c in w)<=1]
    atoms=dict(solo)
    if any(y!=atoms[(w[0],)] for w,y in solo if w):
        return 'time',direct(solo)
    d={(a,b):v-atoms[a,0]-atoms[b,] for (a,b),v in
       [(w,v) for w,v in rows if len(w)==2 and w[1]]}
    return 'context',recover(dict(sorted(d.items())))

def counts(state,w):
    values=(0,)+tuple(state)
    row=[0]*(6 if state else 3)
    prev=0
    for c in w:
        if c:
            row[c-1]+=1
            if state:
                row[c+2]+=values[prev]
        prev=c
    return row

def deploy(structure,rows):
    mode,state=structure
    if mode=='time':
        head=refit(state,rows)
        return emit(state,head),head
    A=np.array([counts(state,w) for w,y in rows])
    h=np.rint(np.linalg.lstsq(A,[y for w,y in rows],rcond=None)[0]).astype(int).tolist()
    nodes=[]
    def add(*x):
        nodes.append(list(x))
        return len(nodes)-1
    event=add('input')
    zero=add('constant',0)
    one=add('constant',1)
    if state:
        value=add('read',6)
        add('write',6,add('gather',event,[0,*state]))
    total=zero
    for j,v in enumerate(h):
        cell=add('read',j)
        inc=add('select',add('compare',event,add('constant',1+j%3)),one if j<3 else value,zero)
        add('write',j,add('combine',cell,inc))
        total=add('combine',total,add('affine',cell,v,0))
    return Program(dict(initial=[0]*(7 if state else 3),nodes=nodes,out=total)),h

def cut(p):
    # Disconnect one writer without altering any head coefficient or other edge.
    import json
    obj=json.loads(p.dump())
    writes=[op for op in obj['nodes'] if op[0]=='write']
    if len(writes)==7:
        node=next(op for op in writes if op[1]==6)
        node[2]=next(i for i,n in enumerate(obj['nodes']) if n==['constant',0])
    return Program(obj)
