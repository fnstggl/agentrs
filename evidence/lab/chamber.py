"""Structural invention for aggregate traces. Conjunctive contacts on one
command are separated from the unknown dynamics of a component.
Events 0=neither, 1=inlet, 2=exhaust. Moore states. Label of state zero is 0.
"""
from .pressure import learner,responses,ALL
from .graph import Program,check
import numpy as np

PLAIN=((0,1,0),(1,1,0)),(0,1)
def senses(ab,W):
    a,b=ab
    return np.where((W&a)==a,1,np.where((W&b)==0,2,0))

def frontier(E,Y,limit=5,up_to=32,cap=50000,start=1):
    """Witness conflicts: equal future events must give equal future
    readings from one state. Cache short future requirements as bit sets.
    The DFS also checks the entire transcript without truncation.
    """
    x,y=E.tolist(),Y.tolist()
    seen={}
    tape=[]
    root=[1,0]
    for word,row in sorted(zip(x,y),key=lambda z:-sum(r!=l for r,l in zip(z[1],z[1][1:]))):
        demands=[]
        for i in range(len(row)+1):
            a,b=(0,1) if i and row[i-1] else (1,0)
            code=1
            for k in range(i,min(i+4,len(row))):
                code=3*code+word[k]
                if row[k]:b|=1<<code
                else:a|=1<<code
            if i==0:
                root[0]|=a
                root[1]|=b
            else:demands.append((a,b))
        path=0
        for i,(e,(a,b)) in enumerate(zip(word,demands)):
            path=path*3+e if path else 3+e
            if path in seen:
                if seen[path]!=row[i]:return [],0
            seen[path]=row[i]
            tape.append((i==0,e,a,b))
    if root[0]&root[1]:return [],0
    # During deterministic stretches only check constraints. They can
    # safely be omitted from the bounds since all actual symbols are checked.
    edges=[[-1]*3 for i in range(limit)]
    L=[0]*limit
    H=[0]*limit
    L[0],H[0]=root
    out=[]
    attempts=0
    def visit(i,s,n):
        nonlocal attempts
        while i<len(tape):
            reset,e,a,b=tape[i]
            if reset:s=0
            u=edges[s][e]
            if u<0:
                for j in range(min(n+1,K)):
                    if (a&H[j]) or (b&L[j]):continue
                    old=L[j],H[j]
                    L[j]|=a
                    H[j]|=b
                    edges[s][e]=j
                    attempts+=1
                    visit(i+1,j,max(n,j+1))
                    L[j],H[j]=old
                    edges[s][e]=-1
                    if attempts>=cap or len(out)>=up_to:break
                return
            if (a&H[u]) or (b&L[u]):return
            s=u
            i+=1
        out.append((tuple(tuple(j if a<0 else a for a in row) for j,row in enumerate(edges[:n])),tuple(v&1 for v in H[:n])))
    for K in range(start,limit+1):
        visit(0,0,1)
        if out or attempts>=cap:break
    return out,attempts

def simulate_model(rule,E):
    g,b=map(np.asarray,rule)
    states=np.zeros(len(E),int)
    out=[]
    for e in E.T:
        states=g[states,e]
        out.append(b[states])
    return np.array(out).T

def say(model,words):
    G,j,rule=model
    X=np.array(words)
    if j<0:return responses([G],X)[0]
    return responses([G[:j]+G[j+1:]],X)[0]+simulate_model(rule,senses(G[j],X))

def localize(Gs,X,Z,budget=50000,cap=5):
    # Residuals outside {0,1} rule out a component before machine induction.
    # Two observations in the same direction with identical measured event
    # prefixes must also be compatible.
    X=np.array(X)
    out=[]
    counter=[0,0,0]
    table=responses(Gs,X)
    plain=[(G,-1,PLAIN) for G,p in zip(Gs,table) if np.array_equal(p,Z)]
    if plain:return plain,counter
    for G,pred in zip(Gs,table):
        for j,pair in enumerate(G):
            counter[0]+=1
            Y=Z-pred+responses([[pair]],X)[0]
            if Y.min()<0 or Y.max()>1:continue
            counter[1]+=1
            changes,n=frontier(senses(pair,X),Y,limit=cap,cap=budget-counter[2])
            counter[2]+=n
            out.extend((G,j,u) for u in changes)
            if counter[2]>=budget:break
        if counter[2]>=budget:break
    return out,counter

def wordbank(seed,q):
    # Same reset price and length as commissioning. Excite, release and
    # stimulate again. Some pulses only engage a subset of controls.
    r=np.random.default_rng([seed,q])
    W=[]
    for i in range(32):
        row=[]
        for j in range(4):
            u=int(r.integers(65536))
            v=int(r.integers(65536))
            row.extend([u,ALL if r.random()<.45 else u|v,v,0 if r.random()<.45 else u&v,
                        u|v,u if r.random()<.5 else u|v,v,v&u])
        W.append(row)
    return W

def rise(seed,q):
    # One rising phase and one falling phase. No second attempt after a drain.
    r=np.random.default_rng([seed,q,104])
    out=[]
    for _ in range(32):
        row=[]
        now=0
        for _ in range(2):
            for j in r.permutation(16):
                now^=1<<int(j)
                row.append(now)
        out.append(row)
    return out

def disambiguate(seed,q):
    # Each trace turns inlets on then enters the common empty configuration
    # without rising again. Two independent permutations of the controls.
    r=np.random.default_rng([seed,q,99])
    out=[]
    for i in range(32):
        h=int(r.integers(65536))|int(r.integers(65536))
        a=h
        row=[a]
        for j in r.permutation(16):
            a&=ALL^(1<<int(j))
            row.append(a)
        out.append(row+[0]*15)
    return out

def choose(models,pool,seed):
    if len(models)<2:return 0,0,0
    sampled=models[::(len(models)+95)//96]
    if all(j<0 for G,j,r in sampled):
        M=responses([G for G,j,r in sampled],pool)
    else:
        M=np.stack([say(m,pool) for m in sampled])
    val=M.var(0).sum(1)
    j=int(val.argmax())
    return j,int(np.max(val)*100000),int(M.size)

def grade(Y,donor,X,flip):
    A=np.array(Y)
    return (max(Y[0])-A if flip else A)-responses([donor],X)[0]

def take(seed,donor,measure,prefix,script=None):
    X=prefix.copy()
    Y=list(map(measure,X))
    work=[0,0,0]
    gs,Z,flip=learner(donor,X,Y,work)
    live=[(g,-1,PLAIN) for g in gs]
    trace=[]
    corpus=gs
    # First learn on one-cycle excitations. Then challenge apparent
    # agreement with repeated excitation and split states on contradiction.
    for q in range(8):
        pool=(rise if q==0 else disambiguate if q<3 else wordbank)(seed,q)
        j,w,c=choose(live,pool,seed) if script is None else (script[q],0,0)
        row=pool[j]
        forecast=[say(m,[row])[0].tolist() for m in live[:2]]
        X.append(row)
        Y.append(measure(row))
        z=grade(Y,donor,X,flip)
        before=len(live)
        charge=[0]*3
        if q<3:
            p=responses(corpus,[row])[:,0]
            corpus=[g for g,k in zip(corpus,(p==z[-1]).all(1)) if k]
            live=[(g,-1,PLAIN) for g in corpus]
        else:
            live,charge=localize(corpus,X,z)
        trace.append([j,before,w,c,len(live),charge,forecast])
    live.sort(key=lambda m:len(m[2][0]))
    return live,X,Y,trace,work

def vm(donor,m):
    # A 16-bit mask is read as two 8-bit strings through an affine
    # high/low temporal encoding. Supply each command as two bytes.
    # The state register stores on the second byte only.
    G,j,R=m
    nodes=[]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x=add('input')
    phase=add('read',0)
    zero=add('constant',0)
    first=add('compare',phase,zero)
    add('write',0,add('affine',phase,-1,1))
    low=add('read',1)
    add('write',1,x)
    result=zero
    for cell,(a,b) in enumerate(tuple(donor)+tuple(G)):
        rule=R if cell==j+len(donor) and j>=0 else PLAIN
        g,y=rule
        s=add('read',cell+2)
        def trigger(k,on):
            def half(i,mask):
                return add('gather',i,[int((v&mask)==(mask if on else 0)) for v in range(256)])
            return add('compare',add('combine',half(low,k%256),half(x,k//256)),add('constant',2))
        e=add('select',trigger(a,True),add('constant',1),add('select',trigger(b,False),add('constant',2),zero))
        v=add('gather',add('combine',add('affine',s,3,0),e),[k for row in g for k in row])
        add('write',cell+2,add('select',first,s,v))
        result=add('combine',result,add('gather',v,list(y)))
    return Program(dict(initial=[0]*(2+len(donor)+len(G)),nodes=nodes,out=result)).dump()
