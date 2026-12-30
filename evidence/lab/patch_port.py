"""Typed binding slots for a portable sequence of three D03 edits."""
from .graph import check
from .patch_editor import checked
from .patch_probe import terminal

NEW=9
EDGE=1
COPY=2


def abstract(n,commands):
    slots={}
    def slot(i):
        check(0<=i<=n)
        return NEW if i==n else slots.setdefault(i,len(slots))
    code=[]
    for token in commands:
        if token[0]=='state':
            code.extend([COPY,slot(token[1]),NEW])
        else:
            check(token[0]=='edge')
            code.extend([EDGE,slot(token[1]),slot(token[3])])
    check(len(code)<=9)
    return bytes(code).ljust(9,b'\0')


def wrong(code):
    # Toggle equality with the source of the first edit. For an
    # isolated copy with no other variable, redirect the same binding
    # to an existing state instead of instantiating a copy.
    data=list(code)
    last=max((i for i in (0,3,6) if code[i]),default=None)
    if last is None:
        return code
    if last==0 and data[0]==COPY:
        data[0],data[2]=EDGE,1
    else:
        j=last+(2 if data[last]==EDGE else 1)
        data[j]=0 if data[j]!=0 else 1
    # Canonicalize after an alias changes the first-use order.
    ids={}
    for i in range(0,last+1,3):
        for j in (i+1,i+2):
            if data[j]!=NEW:
                data[j]=ids.setdefault(data[j],len(ids))
    result=bytes(data)
    check(result!=code)
    return result


def instantiate(base,code,path):
    n=len(base['graph'])
    check(len(code)==9 and abstract(n,path)==code)
    bindings={NEW:n}
    result=[]
    for j,token in enumerate(path):
        op,u,v=code[3*j:3*j+3]
        bindings.setdefault(u,token[1])
        if op==COPY:
            check(v==NEW and token[0]=='state')
            result.append(['state',bindings[u],*token[2:]])
        else:
            check(op==EDGE and token[0]=='edge')
            bindings.setdefault(v,token[3])
            result.append(['edge',bindings[u],token[2],bindings[v],'end'])
    check(result==path and len(bindings)==len(set(bindings.values())))
    return checked(base,result)['graph']


def bind(base,slate,relabel,code):
    bank,head,_,paths,_=slate
    available=list(range(len(paths)))
    matches=[] if code is None else [i for i,path in enumerate(paths)
                          if abstract(len(base['graph']),path)==code]
    ids=matches or available
    i,info=terminal(bank.take(ids),head[ids],relabel)
    j=ids[i]
    graph=instantiate(base,code,paths[j]) if matches else checked(base,paths[j])['graph']
    check(bank.graph(j)==graph)
    return graph,dict(code=None if code is None else code.hex(),matched=len(matches),vote=info,
                     tested=len(paths) if code is not None else 0,index=j,edit=paths[j])
