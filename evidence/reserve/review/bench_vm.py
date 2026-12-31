"""Independently validate D01 updates over every bounded cell assignment."""
from functools import lru_cache

import numpy as np
from joints.review.integer_read import Interpreter
if __package__:
    from . import hall as h
else:
    import hall as h

check = h.check


def released(kind,jobs):
    m = h.model(kind,jobs)
    check(type(jobs) is list and all(type(a) is list for a in jobs),'public lists')
    check(kind=='single' or len(set(m[1]))==24,'distinct pairs')
    return m


def specialize(g,token,order,limit):
    """Constant fold each known token. Also check ranges for unused expressions."""
    accum = []
    def numeric(v):
        return type(v) is int
    def span(v):
        if numeric(v):
            return v,v
        if v[0]=='cell':
            return 0,limit-1
        if v[0]=='index':
            return min(v[1]),max(v[1])
        if v[0]=='if':
            a,b = span(v[2]),span(v[3])
            return min(a[0],b[0]),max(a[1],b[1])
        check(v[0]=='plus','arithmetic index')
        a,b = span(v[1]),span(v[2])
        return a[0]+b[0],a[1]+b[1]
    for op,args in g.instructions:
        if op=='input':
            z = token
        elif op=='constant':
            z = args[0]
        elif op=='read':
            z = ('cell',order.index(args[0]))
        elif op=='write':
            z = None
        elif op=='gather':
            j,table = args
            v = accum[j]
            lo,hi = span(v)
            check(0<=lo<=hi<len(table),'gather safety')
            if numeric(v):
                z = int(table[v])
            else:
                row = tuple(table.tolist())
                check(min(row)>=0 and max(row)<limit,'bounded dynamic lookup')
                z = ('index',row,v)
        elif op=='select':
            a,b,c = [accum[j] for j in args]
            z = (b if a else c) if type(a) is bool else ('if',a,b,c)
        elif op=='compare':
            a,b = [accum[j] for j in args]
            z = (a==b) if numeric(a) and numeric(b) else ('equal',a,b)
        elif op=='combine':
            a,b = [accum[j] for j in args]
            z = a+b if numeric(a) and numeric(b) else ('plus',a,b)
        else:
            raise ValueError('unexpected instruction')
        accum.append(z)
    return accum[g.output],[accum[g.writes[a]] for a in order]


def evaluate(expr,state):
    if type(expr) is int:
        return expr
    op,*args = expr
    if op=='cell':
        check(args[0] in state,'unexpected cell dependency')
        return state[args[0]]
    if op=='index':
        return np.array(args[0])[evaluate(args[1],state)]
    a = evaluate(args[0],state)
    b = evaluate(args[1],state)
    if op=='if':
        return np.where(a,b,evaluate(args[2],state))
    if op=='equal':
        return a==b
    check(op=='plus','expression')
    return a+b


@lru_cache(maxsize=512)
def exhaustive(law,edit,idle,slot,expr):
    """Each output needs the addressed cells. Each store also needs its old value."""
    n = 1 if law=='single' else 2
    levels = {'single':2,'reserve':10,'fill':20}[law]
    columns = sorted(set(range(n)) | ({slot} if slot>=0 else set()))
    grid = np.indices((levels,)*len(columns)).reshape(len(columns),-1)
    state = dict(zip(columns,grid))
    result = evaluate(expr,state)
    a = state[0]
    if law=='single':
        admit = a==0
        change,after = slot==0,1
    else:
        b = state[1]
        same = a==b
        if law=='reserve':
            admit = ~same
            after = a
        else:
            spare = (a<10).astype(int)+(b<10)
            admit = spare>0
            saturated = same | (spare<2)
            after = a%10+(0 if edit=='spare' else 10*saturated)
        if slot>=0:
            change = slot in (0,1) if edit=='propagate' else (a==state[slot])|(b==state[slot])
    if idle:
        admit = np.zeros_like(admit)
    target = admit if slot<0 else np.where(admit & change,after,state[slot])
    check(np.all(target==result),'incorrect transition')
    return len(a)


@lru_cache(maxsize=2048)
def prove(raw,m,edit='intact'):
    kind,jobs = m
    check(edit in ('intact','sham','propagate','spare'),'edit')
    g = Interpreter(raw)
    check(set(g.writes)==set(range(10)) and
          g.initial.tolist()==([0]*10 if kind=='single' else list(range(10))),'reset and cells')
    levels = {'single':2,'reserve':10,'fill':20}[kind]
    columns = [args[1].tolist() for op,args in g.instructions if op=='gather'
               and g.instructions[args[0]][0]=='input']
    wanted = [[10 if kind=='single' else 0,*col] for col in zip(*jobs)]
    check(columns==(wanted[::-1] if edit=='sham' else wanted),'job table operands')
    # Width limit on all arithmetic intermediates, including untaken branches.
    bounds = []
    for op,args in g.instructions:
        if op=='constant':
            k = abs(args[0])
        elif op=='input':
            k = 24
        elif op=='gather':
            k = max(map(abs,args[1].tolist()))
            check(g.instructions[args[0]][0] in ('input','select'),'lookup source')
        elif op=='combine':
            k = sum(bounds[j] for j in args)
        elif op=='select':
            k = max(bounds[j] for j in args[1:])
        else:
            k = levels-1
        check(k<2**31,'arithmetic bound')
        bounds.append(k)
    for token in range(25):
        endpoints = jobs[max(0,token-1)]
        if edit=='sham':
            endpoints = endpoints[::-1]
        order = endpoints+tuple(i for i in range(10) if i not in endpoints)
        bit,next_cells = specialize(g,token,order,levels)
        exhaustive(kind,edit,token==0,-1,bit)
        for slot,row in enumerate(next_cells):
            exhaustive(kind,edit,token==0,slot,row)
    return g.cost


@lru_cache(512)
def execute(raw,inputs):
    graph = Interpreter(raw)
    data = np.asarray(inputs,dtype=np.int64)
    check(data.ndim==2 and data.shape[1] in (14,24) and len(inputs)>0,'session batch')
    states = list(graph.initial)
    bits = np.zeros_like(data)
    for j,t in enumerate(data.T):
        states,b = graph.step(t,states)
        bits[:,j] = b
    check(np.all((bits==0)|(bits==1)),'binary response')
    return bits.astype(np.uint8).tobytes()
