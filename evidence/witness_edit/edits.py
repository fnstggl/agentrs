"""Budgeted D01 synthesis through actual typed data edges, no primitive IDs
from the task. Integer references in D01 are topologically ordered.
"""
import json
from lab.graph import Program

# Positions in each serialized node that refer to earlier nodes.
INT={'read':(), 'input':(), 'constant':(), 'write':(2,), 'compare':(1,2),
     'select':(2,3),'combine':(1,2),'affine':(1,),'repeat':(1,),'gather':(1,)}

def candidates(parent):
    # Describe edits rather than carrying an unbounded list of programs.
    ns=parent.ops
    fields=[j for j,a in enumerate(ns) if a[0] not in ('write','compare')]
    for i,node in enumerate(ns):
        for port in INT[node[0]]:
            for src in fields:
                if src<i and src!=node[port]:
                    yield ('wire',i,port,src)
    # A delayed value may flow back from a later node, even the output.
    # This construction creates a new cell and two nodes.
    for i,node in enumerate(ns):
        for port in INT[node[0]]:
            for src in fields:
                yield ('delay',i,port,src)

def change(parent,edit):
    kind,i,port,src=edit
    obj=json.loads(parent.dump())
    ns=obj['nodes']
    if kind=='wire':
        ns[i][port]=src
    elif kind=='delay':
        cell=len(obj['initial'])
        obj['initial'].append(0)
        for row in ns:
            for pos in INT[row[0]]:row[pos]+=1
            if row[0]=='select':row[1]+=1
        ns[i][port]=0
        ns.insert(0,['read',cell])
        ns.append(['write',cell,src+1])
        obj['out']+=1
    else:raise ValueError('edit')
    return Program(obj)

def fitted(vm,head):
    obj=json.loads(vm.dump())
    obj['nodes'].append(['gather',obj['out'],list(map(int,head))])
    obj['out']=len(obj['nodes'])-1
    return Program(obj)

def round_robin(parents):
    streams=[iter(candidates(p)) for p in parents]
    while streams:
        more=[]
        for i,s in enumerate(streams):
            res=next(s,None)
            if res is not None:
                yield parents[i],res
                more.append((parents[i],s))
        parents=[p for p,s in more]
        streams=[s for p,s in more]
