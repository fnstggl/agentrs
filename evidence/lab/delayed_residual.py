"""Infer a latent bit from an observed error, then explain its dynamics recursively.

The learner receives only an alphabet size, a library of binary responses
and reset traces. A candidate may read the current letter and its registers.
If a register's next value is ambiguous, posit another register that codes
the discrepancy. Fit that register one step further into each trace.
"""
from itertools import product
from collections import Counter
from .graph import Program, check

def bit(g,a,b):
    return (g>>(a+2*b))&1

def reversible(ops):
    # Either value can be recovered given the base bit and the reply.
    return [g for g in sorted(set(ops)) if all(bit(g,x,0)==x and bit(g,x,1)!=x for x in (0,1))]

def infer(traces,ops,size,cap=3,budget=10000):
    check(1<=size<=32 and 0<=cap<=5 and 1<=budget)
    check(all(len(x)==len(y) and len(x)>cap and min(x)>=0 and max(x)<size and set(y)<={0,1} for x,y in traces))
    letters=[list(x) for x,y in traces]
    observed=[list(y) for x,y in traces]
    w=Counter()
    gates=reversible(ops)
    solutions=[]
    def extend(ids,values,tables):
        depth=len(tables)
        check(len(ids)==len(values))
        counts=[[0,0] for _ in range(size<<depth)]
        resets={}
        for xs,ys in zip(ids,values):
            check(len(xs)==len(ys))
            if xs[0] in resets and resets[xs[0]]!=ys[0]:
                w['reject_reset']+=1
                return
            resets[xs[0]]=ys[0]
            for i,b in zip(xs,ys):
                counts[i][b]+=1
                w['rows']+=1
        # Prefer a short, deterministic completion when sufficient.
        if all(not a or not b for a,b in counts):
            solutions.append((tables+[tuple(int(b>a) for a,b in counts)],sum(not a and not b for a,b in counts)))
            return
        if depth==cap or not gates:
            w['reject_ambiguity']+=1
            return
        choices=[]
        for i,(a,b) in enumerate(counts):
            if i in resets:choices.append((resets[i],))
            elif a and b:choices.append((int(b>a),int(a>=b)))
            else:choices.append((int(b>a),))
        g=gates[0]
        for table in product(*choices):
            if w['proposals']>=budget:
                w['truncated']+=1
                break
            w['proposals']+=1
            more,targets=[],[]
            for xs,ys in zip(ids,values):
                latent=[int(bit(g,table[i],0)!=v) for i,v in zip(xs,ys)]
                check(not latent[0])
                more.append([i+(size<<depth)*s for i,s in zip(xs[:-1],latent[:-1])])
                targets.append(latent[1:])
            extend(more,targets,tables+[table])
    extend(letters,observed,[])
    w['solutions']=len(solutions)
    if not solutions:return None,w
    # Prefer fewer registers then fewer unused terminal cells.
    tables,blank=min(solutions,key=lambda x:(len(x[0]),x[1]))
    w['empty_terminal']=blank
    return (tables,gates[0] if len(tables)>1 else None),w

def emit(model,cut=None):
    tables,g=model
    size=len(tables[0])
    depth=len(tables)-1
    check(cut is None or 0<=cut<depth)
    nodes=[]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    address=add('input')
    z=add('constant',0)
    regs=[add('read',i) for i in range(depth)]
    for j,table in enumerate(tables):
        check(len(table)==size<<j)
        base=add('gather',address,list(table))
        if j<depth:
            state=z if cut==j else regs[j]
            both=add('combine',base,add('affine',state,2,0))
            value=add('gather',both,[g>>i&1 for i in range(4)])
            address=add('combine',address,add('affine',regs[j],size<<j,0))
        else:value=base
        if j==0:out=value
        else:add('write',j-1,value)
    return Program(dict(initial=[0]*depth,nodes=nodes,out=out)).dump()
