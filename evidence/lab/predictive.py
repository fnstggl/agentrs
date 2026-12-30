"""Freeze an executable recurrent graph of answers to future tests.

A coordinate is the answer a source instrument would give after a suffix.
Only reset-and-read observations are available. The closure language is
engineered: binary constants, copies and negations selected by command.
"""
import json
import numpy as np
from .graph import Program,check,index


def infer(prefixes,ask,cap=16,limit=8192):
    check(() in prefixes and 0<cap<=24)
    data={}
    def query(w):
        if w not in data:
            check(len(data)<limit)
            data[w]=index(ask(w),2)
        return data[w]
    def column(test):
        return tuple(query(p+test) for p in prefixes)
    tests=[]
    rule={}
    def add(test,values):
        if len(tests)==cap:
            return False
        j=len(tests)
        tests.append(test)
        rule[values]=(j,0)
        rule[tuple(1-v for v in values)]=(j,1)
        return True
    def result(machine,why):
        return machine,dict(readings=len(data),moves=sum(map(len,data)),tests=tests,
                            reason=why)
    head=column(())
    if len(set(head))==1:
        return result(None,'constant source sample')
    add((),head)
    edges=[]
    # Appending a command to a prefix is equivalent to prepending it
    # to the suffix. Keep extending until every update has an explanation.
    for s in tests:
        inputs=[]
        for a in range(4):
            t=(a,)+s
            v=column(t)
            if len(set(v))==1:
                code=(-1,v[0])
            else:
                if v not in rule and not add(t,v):
                    return result(None,'coordinate cap')
                code=rule[v]
            inputs.append(code)
        edges.append(inputs)
    skeleton=json.dumps(dict(initial=[query(s) for s in tests],edges=edges),
                        sort_keys=True,separators=(',',':'))
    return result(skeleton,'closed on observed prefixes')


def compile_frozen(skeleton,weights):
    g=json.loads(skeleton)
    n=len(g['initial'])
    check(0<n<=24 and len(g['edges'])==n and len(weights)==n+1)
    nodes=[]
    shared={}
    def emit(op,*args):
        k=(op,*args)
        if k not in shared:
            shared[k]=len(nodes)
            nodes.append(list(k))
        return shared[k]
    x=emit('input')
    regs=[emit('read',j) for j in range(n)]
    for j,v in enumerate(g['initial']):
        index(v,2)
        edges=g['edges'][j]
        check(len(edges)==4)
        opts=[]
        for src,invert in edges:
            index(invert,2)
            if src==-1:
                r=emit('constant',invert)
            else:
                r=regs[index(src,n)]
                if invert:
                    r=emit('affine',r,-1,1)
            opts.append(r)
        z=opts[-1]
        for a in range(2,-1,-1):
            if opts[a]!=z:
                z=emit('select',emit('compare',x,emit('constant',a)),opts[a],z)
        emit('write',j,z)
    # No output parameter can feed a register. Use an integer threshold.
    check(all(type(w) is int and abs(w)<=256 for w in weights))
    shift=256
    check(sum(abs(w) for w in weights)<=shift)
    val=emit('constant',weights[0]+shift)
    for r,w in zip(regs,weights[1:]):
        val=emit('combine',val,emit('affine',r,w,0))
    out=len(nodes)
    nodes.append(['gather',val,[int(i>shift) for i in range(2*shift+1)]])
    return Program(dict(initial=g['initial'],nodes=nodes,out=out))


def states(skeleton,words):
    n=len(json.loads(skeleton)['initial'])
    base=compile_frozen(skeleton,[0]*(n+1))
    rows=[]
    for w in words:
        s=base.initial
        for x in w:
            s=base.step(s,index(x,4))[0]
        rows.append(s)
    return rows


def fit(skeleton,rows):
    check(len(rows)>0)
    h=np.array(states(skeleton,[w for w,y in rows]),float)
    a=np.column_stack([np.ones(len(rows)),h])
    y=np.array([2*index(y,2)-1 for w,y in rows])
    w=np.linalg.solve(a.T@a+.25*np.eye(a.shape[1]),a.T@y)
    weights=np.trunc(w*256/max(1e-9,float(abs(w).sum()))).astype(int).tolist()
    return compile_frozen(skeleton,weights).dump()
