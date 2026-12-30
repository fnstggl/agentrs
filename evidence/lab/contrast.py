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

def initial(ask):
    e=Editor()
    rows=[((),ask(()))]
    for t in range(7):
        i=t%3
        w=pulse(i+1,t//3)
        v=ask(w)
        e.hear(i,v)
        rows.append((w,v))
    return e,rows

def acquire(ask,blind=False):
    e,rows=initial(ask)
    trace=[]
    flat=all(len(set(r))==1 for r in e.rows)
    # One column observes a difference under each possible predecessor.
    column=((1,1),(2,1),(3,1))
    fixed=order(None) if flat else column+((1,2),(1,3))
    d={}
    for t in range(8):
        if t<3 or flat or (t<5 and (blind or pivot(d))):
            x=fixed[t] if blind else column[t] if t<3 else next_pair(d)
            baseline=e.rows[x[0]-1][1]+e.rows[x[1]-1][0]
            trace.append(dict(word=x,before=[baseline+c for c in forecast(d,x)],state=recover(d)))
            y=ask(x)
            d[x]=y-baseline
        else:
            i,event=e.choose(blind)
            x=pulse(i+1,len(e.rows[i]))
            trace.append(dict(word=x,before=[v for a,v in event['rivals']],state=None))
            y=ask(x)
            e.hear(i,y)
        rows.append((x,y))
    graph=(e.lock(),recover(d))
    for x in PAIRS:
        if x not in d:
            rows.append((x,ask(x)))
    while len(rows)<32:
        i=min(range(3),key=lambda k:len(e.rows[k]))
        w=pulse(i+1,len(e.rows[i]))
        v=ask(w)
        rows.append((w,v))
        e.hear(i,v)
    return graph,rows,trace

def batch(rows):
    from .propagation_trial import direct
    solo=[(w,y) for w,y in rows if sum(c>0 for c in w)<=1]
    atoms=dict(solo)
    d={(a,b):v-atoms[a,0]-atoms[b,] for (a,b),v in
       [(w,v) for w,v in rows if len(w)==2 and w[1]]}
    return direct(solo),recover(dict(sorted(d.items())))

def counts(state,w):
    values=(0,)+tuple(state)
    row=[0]*3
    prev=0
    for c in w:
        if c:
            row[c-1]+=values[prev]
        prev=c
    return row

def deploy(structure,rows):
    from .propagate import features
    import json
    a,state=structure
    if not state:
        head=refit(a,rows)
        return emit(a,head),head
    A=np.array([features(a,w).tolist()+counts(state,w) for w,y in rows])
    h=np.rint(np.linalg.lstsq(A,[y for w,y in rows],rcond=None)[0]).astype(int).tolist()
    obj=json.loads(emit(a,h[:-3]).dump())
    nodes=obj['nodes']
    def add(*x):
        nodes.append(list(x))
        return len(nodes)-1
    event=0
    zero=add('constant',0)
    pos=len(obj['initial'])
    obj['initial']+=[0]*4
    value=add('read',pos)
    add('write',pos,add('gather',event,[0,*state]))
    total=obj['out']
    for j,v in enumerate(h[-3:]):
        cell=add('read',pos+1+j)
        inc=add('select',add('compare',event,add('constant',1+j)),value,zero)
        add('write',pos+1+j,add('combine',cell,inc))
        total=add('combine',total,add('affine',cell,v,0))
    obj['out']=total
    return Program(obj),h

def cut(p):
    import json
    obj=json.loads(p.dump())
    writes=[op for op in obj['nodes'] if op[0]=='write']
    for node in writes:
        if obj['nodes'][node[2]][0]=='gather':
            node[2]=next(i for i,n in enumerate(obj['nodes']) if n==['constant',0])
    return Program(obj)
