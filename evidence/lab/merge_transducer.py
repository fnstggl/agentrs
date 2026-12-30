"""Cold deterministic transducer inference from ordered I/O pairs.

Build a prefix tree. Try to merge the next reachable node into each
established state, recursively identifying any successors made equal
by determinism. Reject a merge if any shared action emits a different
response. Breadth first, ties broken by letter, no access to the target.
"""
from collections import Counter
from .graph import Program,check

def prefix(data):
    nodes=[{}]
    for xs,ys in data:
        check(len(xs)==len(ys))
        p=0
        for a,y in zip(xs,ys):
            if a not in nodes[p]:
                nodes[p][a]=(y,len(nodes))
                nodes.append({})
            t,p=nodes[p][a]
            check(t==y)
    return nodes

def fold(tree,left,right,work):
    # Copy only touched dictionaries. Redirect all incoming edges on success.
    jump={}
    changed={}
    def follow(i):
        while i in jump:i=jump[i]
        return i
    todo=[(left,right)]
    while todo:
        a,b=map(follow,todo.pop())
        if a==b:continue
        work['identifications']+=1
        jump[b]=a
        into=changed.setdefault(a,dict(tree[a]))
        for x,z in changed.get(b,tree[b]).items():
            work['comparisons']+=1
            if x in into:
                t,i=into[x]
                if t!=z[0]:return None
                todo.append((i,z[1]))
            else:into[x]=z
    return {i:{x:(y,follow(p)) for x,(y,p) in changed.get(i,row).items()} for i,row in tree.items() if i not in jump}

def learn(data,alphabet,limit=10000):
    w=Counter()
    root=dict(enumerate(prefix(data)))
    w['prefixes']=len(root)
    core=[0]
    while True:
        core=[i for i in core if i in root]
        # All established states precede their newly introduced successors.
        frontier=[root[i][a][1] for i in core for a in sorted(root[i]) if root[i][a][1] not in core]
        if not frontier:break
        test=frontier[0]
        for candidate in core:
            if w['trials']>=limit:return None,w
            w['trials']+=1
            after=fold(root,candidate,test,w)
            if after is not None:
                root=after
                break
            w['rejected']+=1
        else:core.append(test)
    table=[]
    for i in core:
        row=[]
        for a in range(alphabet):
            if a not in root[i]:w['missing']+=1
            y,p=root[i].get(a,(0,0))
            row.append((y,core.index(p)))
        table.append(row)
    check(all(predict(table,x)==list(y) for x,y in data))
    return table,w

def predict(table,xs):
    s=0
    result=[]
    for x in xs:
        y,s=table[s][x]
        result.append(y)
    return result

def compile_table(table):
    size=len(table[0])
    check(all(len(row)==size for row in table))
    t=[z for row in table for z in row]
    nodes=[['input'],['read',0],['affine',1,size,0],['combine',0,2],
           ['gather',3,[z[0] for z in t]],['gather',3,[z[1] for z in t]],['write',0,5]]
    return Program(dict(initial=[0],nodes=nodes,out=4)).dump()
