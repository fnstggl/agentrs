"""D03. Residual-local finite state program synthesis. Handwritten grammar.
Edits are token streams. State additions have independently bound outgoing edges.
No target graph or scoring interface is visible to the generator.
"""
from itertools import product
from .graph import check,index
from .export import compile_table


def errors(model,traces):
    p=compile_table(model['graph'],model['labels'])
    wrong=[]
    for word,y in traces:
        check(len(y)==len(word)+1)
        st=p.initial
        for i,u in enumerate(word):
            prev=st[0]
            st,_=p.step(st,index(u,4))
            pred=p.step(st,0)[1]
            if pred!=y[i+1]:
                wrong.append((prev,u,st[0],pred,index(y[i+1],4)))
    return wrong


def apply(model,stream):
    t=[row[:] for row in model['graph']]
    y=list(model['labels'])
    n=len(t)
    stream=iter(stream)
    def take():
        v=next(stream,None)
        check(type(v) in (str,int))
        return v
    op=take()
    s=index(take(),n)
    u=index(take(),4)
    if op=='edge':
        z=index(take(),n)
        check(z!=t[s][u])
        t[s][u]=z
    elif op=='state':
        y.append(index(take(),4))
        t.append([index(take(),n+1) for _ in range(4)])
        t[s][u]=n
    else:
        raise ValueError('unknown edit')
    end=object()
    check(take()=='end' and next(stream,end) is end)
    compile_table(t,y)
    return dict(graph=t,labels=y)


def emit(model,residual):
    s,u,old,pred,label=residual
    t=model['graph']
    n=len(t)
    # Rank destinations by whether the new symbol has been seen there.
    for j in sorted(range(n),key=lambda j:model['labels'][j]!=label):
        yield iter(('edge',s,u,j,'end'))
    # First try a clone of the old continuation, then all rewires in
    # increasing per-slot preference. Each slot can self-reference.
    choices=[tuple(dict.fromkeys([z,n,*range(n)])) for z in t[old]]
    for bindings in product(*choices):
        yield iter(('state',s,u,label,*bindings,'end'))


def edit(model,traces,meter,limit=64):
    check(type(limit) is int and 0<=limit<=4096)
    active=[emit(model,r) for r in dict.fromkeys(errors(model,traces))]
    while active and limit:
        ongoing=[]
        for g in active:
            if limit==0:
                return
            stream=next(g,None)
            if stream is None:
                continue
            ongoing.append(g)
            limit-=1
            tokens=list(stream)
            why=None
            try:
                c=apply(model,tokens)
            except ValueError as e:
                why=str(e)
                c=None
            meter.add('deployment',proposals=1,rejected=int(c is None),calls=1)
            yield dict(tokens=tokens,candidate=c,reason=why)
        active=ongoing
