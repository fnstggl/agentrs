"""D02. Compile the transition table only. Discard old labels and their partition.
Readout precedes transition. Append one dummy input to observe the final state.
"""
from .graph import Program,check,index


def transitions(t):
    check(type(t) is list and 0<len(t)<=4096)
    for row in t:
        check(type(row) is list and len(row)==4)
        for j in row:
            index(j,len(t))
    return t


def compile_table(graph,labels):
    t=transitions(graph)
    check(type(labels) is list and len(t)==len(labels))
    for y in labels:
        index(y,4)
    return Program(dict(initial=[0],nodes=[['read',0],['input'],['affine',0,4,0],
        ['combine',2,1],['gather',3,[j for row in t for j in row]],['write',0,4],
        ['gather',0,labels]],out=6))


def bridge(export,traces):
    check(type(export) is dict and set(export)=={'graph','labels'})
    t=transitions(export['graph'])
    y=[None]*len(t)
    count=0
    for word,obs in traces:
        check(len(word)+1==len(obs))
        state=0
        for i,lamp in enumerate(obs):
            if i:
                state=t[state][index(word[i-1],4)]
            index(lamp,4)
            check(y[state] in (None,lamp))
            y[state]=lamp
            count+=1
    check(count>0)
    unseen=[j for j,c in enumerate(y) if c is None]
    return compile_table(t,[0 if c is None else c for c in y]),dict(
        labels_seen=count,unobserved=unseen,default=0,partition_retained=False)


def materialize(program,n):
    check(type(n) is int and 0<n<=4096 and program.initial==(0,))
    t,y=[],[]
    for state in range(n):
        row=[]
        label=None
        for a in range(4):
            dest,v=program.step((state,),a)
            check(len(dest)==1 and label in (None,v))
            row.append(index(dest[0],n))
            label=index(v,4)
        t.append(row)
        y.append(label)
    return dict(graph=t,labels=y)
