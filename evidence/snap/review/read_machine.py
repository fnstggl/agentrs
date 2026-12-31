"""D01 validator, integer batch executor and compositional transition check."""
import json
import numpy as np
if __package__:
    from .read_world import binary,fields,require,sha,signal
else:
    from read_world import binary,fields,require,sha,signal


def integer(v):
    require(type(v) is int and -(1<<31)<=v<(1<<31),'D01 int')
    return v


def safe(v):
    require(v.min()>=-(1<<31) and v.max()<(1<<31),'overflow')
    return v


class Machine:
    def __init__(self,blob):
        require(type(blob) is str and len(blob)<=10**6)
        obj=json.loads(blob)
        require(set(obj)=={'initial','nodes','out'} and binary(obj)==blob.encode(),'canonical')
        self.q=obj['initial']
        require(type(self.q) is list and len(self.q)<=32)
        for z in self.q:
            integer(z)
        self.n=len(self.q)
        self.out=integer(obj['out'])
        self.ops=[]
        self.stores={}
        self.charge=0
        types=[]
        def check(i,v='number'):
            require(0<=integer(i)<len(types) and types[i]==v,'D01 argument')
        nodes=obj['nodes']
        require(type(nodes) is list and 1<=len(nodes)<=256)
        for i,node in enumerate(nodes):
            require(type(node) is list and 1<=len(node)<=5)
            op,*p=node
            k='number'
            if op=='constant':
                a,=p
                integer(a)
            elif op=='input':
                require(not p)
            elif op=='read':
                a,=p
                require(0<=integer(a)<self.n)
            elif op=='write':
                a,b=p
                require(0<=integer(a)<self.n and a not in self.stores,'one delayed write')
                check(b)
                self.stores[a]=b
                k='store'
            elif op=='select':
                a,b,c=p
                check(a,'bool')
                check(b)
                check(c)
            elif op in ('compare','combine'):
                a,b=p
                check(a)
                check(b)
                if op=='compare':
                    k='bool'
            elif op=='gather':
                a,t=p
                check(a)
                require(type(t) is list and 1<=len(t)<=16384)
                self.charge+=len(t)
                p[1]=np.asarray([integer(v) for v in t],dtype='i8')
            elif op in ('repeat','affine'):
                if op=='repeat':
                    require(len(p)==4 and 1<=integer(p[-1])<=32)
                    self.charge+=p[-1]
                else:
                    require(len(p)==3)
                    p.append(1)
                check(p[0])
                integer(p[1])
                integer(p[2])
            else:
                raise ValueError('D01 opcode')
            types.append(k)
            self.ops.append((op,*p))
            self.charge+=1
        require(self.charge<=65536)
        check(self.out)
        self.metadata=dict(sha=sha(blob.encode()),bytes=len(blob.encode()),charge=self.charge,
                           cells=self.n,nodes=len(nodes))

    def step(self,x,state):
        """Evaluate every D01 node before committing simultaneous writes."""
        values=[]
        for op,*p in self.ops:
            if op=='write':
                v=None
            elif op=='read':
                v=state[p[0]]
            elif op=='constant':
                v=np.full_like(x,p[0])
            elif op=='input':
                v=x
            elif op=='combine':
                v=safe(values[p[0]]+values[p[1]])
            elif op=='compare':
                v=values[p[0]]==values[p[1]]
            elif op=='select':
                v=np.where(*(values[j]for j in p))
            elif op=='gather':
                index,table=p
                i=values[index]
                require(i.min()>=0 and i.max()<len(table),'gather range')
                v=table[i]
            else:
                index,w,b,n=p
                v=values[index]
                for _ in range(n):
                    v=safe(v*w+b)
            values.append(v)
        nxt=np.stack([values[self.stores[j]] if j in self.stores else state[j] for j in range(self.n)]) if self.n else state
        return nxt,values[self.out]

    def proof(self,s):
        """Execute the literal D01 at every possible state and input."""
        if __package__:
            from .read_focus import automaton
        else:
            from read_focus import automaton
        fields(s)
        n=int(s[1]>0)
        require(self.q==[0]*n,'reset')
        count=len(s[2]) if n else 1
        prior,x=np.indices((count,256)).reshape(2,-1)
        state,v=self.step(x,prior[None,:][:n])
        t,label=automaton(s)
        require(np.array_equal(label[:count].ravel(),v),'D01 outputs')
        if n:
            require(np.array_equal(state[0],t.ravel()),'D01 focus')
        self.outputs=v.reshape(count,256)
        self.transition=state[0].reshape(count,256)if n else np.zeros((1,256),dtype='i8')
        return len(x)

    def release(self,x,goals,s):
        """Chain verified VM transitions and compare all paid and goal responses."""
        if not hasattr(self,'outputs'):
            self.proof(s)
        mats=[np.asarray(x),*goals]
        require([u.shape[1] for u in mats]==[4,12,12])
        padded=np.vstack([np.pad(mats[0],((0,0),(0,8))),*mats[1:]])
        expected,states=signal(s,padded)
        prior=np.zeros(len(padded),dtype='i8')
        out=[]
        for i,w in enumerate(padded.T):
            out.append(self.outputs[prior,w])
            prior=self.transition[prior,w]
            if self.n:
                require(np.array_equal(states[:,i],prior),'VM state')
        out=np.stack(out,axis=1)
        require(np.array_equal(out,expected),'VM trajectory')
        return out[:len(x),:4],out[len(x):].ravel()


def lower(s):
    """Rebuild the example DAG. Compare via a signed range lookup after adding 466."""
    fields(s)
    nodes={}
    def emit(*v):
        return nodes.setdefault(v,len(nodes))
    def square(axis,b):
        return emit('gather',axis,tuple((i-b)**2 for i in range(16)))
    token=emit('input')
    x=emit('gather',token,tuple(range(16))*16)
    threshold,credit,handles=s
    if threshold:
        out=emit('gather',x,tuple(int(i>=threshold)for i in range(16)))
    else:
        y=emit('gather',token,tuple(i//16 for i in range(256)))
        if credit:
            prev=emit('read',0)
        for i,(q,color) in enumerate(handles):
            idx=emit('constant',i)
            cost=emit('combine',square(x,q%16),square(y,q//16))
            if credit:
                same=emit('compare',prev,idx)
                correction=emit('select',same,emit('constant',-credit),emit('constant',0))
                cost=emit('combine',cost,correction)
            if not i:
                slot,low=idx,cost
            else:
                delta=emit('combine',cost,emit('affine',low,-1,466))
                closer=emit('gather',delta,(1,)*466+(0,)*467)
                use=emit('compare',closer,emit('constant',1))
                slot=emit('select',use,idx,slot)
                if i+1<len(handles):
                    low=emit('select',use,cost,low)
        if credit:
            emit('write',0,slot)
        out=emit('gather',slot,tuple(c for q,c in handles))
    return binary(dict(initial=[0]*int(credit>0),nodes=list(nodes),out=out)).decode()
