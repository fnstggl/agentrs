"""Independent symbolic state, parity and D01 readers for waypoint programs."""
from itertools import product
import numpy as np
if __package__:
    from . import survey_math as a
else:
    import survey_math as a

CODES=list(product(range(2),range(2),range(3),range(3)))
TARGET={'lag':(1,1,1,1),'run':(0,1,1,0)}


def aliases():
    # A choice between independently named earlier visits is characterized
    # by its equality bit for every possible binary labeling of the visits.
    # Minimize all transducers for arbitrary old, saved, turn and current bits.
    states=list(product(CODES,(0,1),(0,1)))
    color=dict.fromkeys(states,0)
    def transition(c,p,m,repeat,new):
        prior=(p,m)[c[repeat]]
        stored=(m,p,new)[c[2+repeat]]
        return int(prior!=new),color[c,new,stored]
    depth=0
    while True:
        depth+=1
        ids={}
        next_color={}
        for state in states:
            sig=tuple(transition(*state,r,new) for r,new in product(range(2),repeat=2))
            next_color[state]=ids.setdefault(sig,len(ids))
        if next_color==color:
            break
        color=next_color
    classes={}
    for code in CODES:
        start=tuple(transition(code,p,p,0,new) for p,new in product(range(2),repeat=2))
        classes.setdefault(start,[]).append(code)
    return list(classes.values()),depth


GROUPS,DEPTH=aliases()
REPS=[g[0] for g in GROUPS]


def refer(x,code):
    # Last write occurrence determines the saved site. A selected time
    # index never decreases, even if the two write choices alternate.
    paths=a.locations(x)
    cmd=np.asarray(x)[:,1:]
    rep=(np.diff(cmd,axis=1,prepend=4)==0).astype(int)
    mode=np.array(code[2:])[rep]
    j=np.arange(cmd.shape[1])
    writes=np.where(mode>0,j+mode-1,0)
    saved=np.maximum.accumulate(np.pad(writes,((0,0),(1,0))),axis=1)[:,:-1]
    when=np.where(np.asarray(code[:2])[rep],saved,j)
    return paths[:,1:],np.take_along_axis(paths,when,axis=1)


def simulate(model,x):
    if model['kind']!='program':
        return a.predict(model,x)
    pos,ref=refer(x,model['code'])
    f=np.asarray(model['field'])
    return 1+(f[pos]!=f[ref])


def feasible(x,y):
    # Signed union with the smallest address as root. Stationary calibrations
    # have no measured phase and do not enter the support.
    d=(np.abs(y[2:])-1).ravel().tolist()
    found=[]
    for code in REPS:
        pos,ref=refer(x[2:],code)
        root=list(range(576))
        bit=[0]*576
        seen=set()
        def top(i):
            p=0
            while i!=root[i]:
                p^=bit[i]
                i=root[i]
            return i,p
        for i,j,z in zip(pos.ravel().tolist(),ref.ravel().tolist(),d,strict=True):
            seen.update((i,j))
            lhs,s=top(i)
            rhs,t=top(j)
            flip=z^s^t
            if lhs==rhs:
                if flip:
                    break
                continue
            root[max(lhs,rhs)]=min(lhs,rhs)
            bit[max(lhs,rhs)]=flip
        else:
            tags=np.full(576,-1,int)
            labels=np.zeros(576,np.int8)
            bases={}
            for site in sorted(seen):
                center,v=top(site)
                tags[site]=bases.setdefault(center,len(bases))
                labels[site]=1-2*v
            found.append((code,tags,labels))
    return found


def encode(m):
    if m['kind']!='program':
        return a.encode(m)
    code=m['code']
    a.check(type(code) is list and all(type(i) is int for i in code) and tuple(code) in CODES,'code')
    f=m['field']
    a.check(set(m)=={'kind','field','code'} and type(f) is list and len(f)==576 and
            all(type(i) is int and i in (0,1) for i in f),'field')
    ops=[['input'],['read',0],['constant',0],['compare',1,2],['constant',1],['write',0,4],
         ['constant',4],['select',3,6,0],['write',4,7],['read',1],['affine',9,5,0],
         ['combine',10,7],['gather',11,a.STEPS],['select',3,0,12],['write',1,13],
         ['gather',13,f],['read',2],['read',3],['write',2,15]]
    ref01=[(16,17)[v] for v in code[:2]]
    keep01=[(17,16,15)[v] for v in code[2:]]
    if ref01[0]!=ref01[1] or keep01[0]!=keep01[1]:
        ops.extend([['read',4],['compare',19,7]])
    def choice(pair):
        if pair[0]==pair[1]:
            return pair[0]
        candidate=['select',20,pair[1],pair[0]]
        if candidate not in ops:
            ops.append(candidate)
        return ops.index(candidate)
    ref,write=choice(ref01),choice(keep01)
    at=len(ops)
    ops.extend([['select',3,15,write],['write',3,at],['compare',15,ref],['constant',2],
                ['select',at+2,4,at+3]])
    return a.canonical(dict(nodes=ops,initial=[0,0,0,0,4],out=at+4))


def execute(m,raw,x):
    a.check(encode(m).decode()==raw,'program bytes')
    if m['kind']!='program':
        return a.execute(raw,x)
    # Interpret the validated instructions with newly staged state on each step.
    import json
    z=json.loads(raw)
    cells=z['initial']
    nodes=z['nodes']
    arr=np.asarray(x)
    outputs=[]
    for token in arr.T:
        pending={}
        v=[]
        for op,*arg in nodes:
            if op=='input':
                q=token
            elif op=='read':
                q=cells[arg[0]]
            elif op=='write':
                pending[arg[0]]=v[arg[1]]
                q=None
            elif op=='constant':
                q=arg[0]
            elif op=='compare':
                q=v[arg[0]]==v[arg[1]]
            elif op=='select':
                q=np.where(v[arg[0]],v[arg[1]],v[arg[2]])
            elif op=='combine':
                q=v[arg[0]]+v[arg[1]]
            elif op=='affine':
                q=v[arg[0]]*arg[1]+arg[2]
            else:
                a.check(op=='gather','opcode')
                ix=v[arg[0]]
                a.check(np.all(ix>=0),'index')
                q=np.take(arg[1],ix)
            v.append(q)
        cells=[pending[j] for j in range(5)]
        outputs.append(v[z['out']])
    return np.stack(outputs[1:],axis=1)
