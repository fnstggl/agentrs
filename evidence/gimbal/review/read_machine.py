"""D01 validator, integer batch executor and compositional transition check."""
import json
import numpy as np
if __package__:
    from .read_world import binary,fields,MUL,PROJ,require,sha,signal,transition
else:
    from read_world import binary,fields,MUL,PROJ,require,sha,signal,transition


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
        nxt=np.stack([values[self.stores[j]] if j in self.stores else state[j] for j in range(self.n)])
        return nxt,values[self.out]

    def proof(self,s):
        """All 117 inputs from each orientation and legal latch, reachable or not."""
        n=1+int(s[0]==3)
        require(self.n==n and self.q==[0]*n,'reset')
        u,t,x=np.indices((24,n,117)).reshape(3,-1)
        before=np.stack([u,t][:n])
        state,v=self.step(x,before)
        key,i=np.divmod(x,9)
        orient,latch=transition(s,u,t,key)
        require(np.array_equal(state,np.stack([orient,latch][:n])),'transition')
        require(np.array_equal(v,PROJ[orient,i]),'component')
        return len(x)

    def release(self,x,goals,s):
        mats=[np.asarray(x),*goals]
        require([w.shape[1] for w in mats]==[8,12,16])
        padded=np.vstack([np.pad(w,((0,0),(0,16-w.shape[1])))for w in mats])
        before=np.zeros((self.n,len(padded)),dtype='i8')
        expect,states=signal(s,padded)
        output=[]
        for i,w in enumerate(padded.T):
            before,y=self.step(w,before)
            require(np.array_equal(before.T,states[:,i]),'state')
            output.append(y)
        out=np.stack(output,axis=1)
        require(np.array_equal(out,expect),'component')
        return out[:len(x),:8],np.r_[out[len(x):len(x)+64,:12].ravel(),out[len(x)+64:].ravel()]


def lower(s):
    """Canonical DAG pattern inferred from development-independent fixture bytes."""
    p,f,c=fields(s)
    nodes={}
    def emit(*v):
        return nodes.setdefault(v,len(nodes))
    def lookup(a):
        return emit('gather',token,tuple(map(int,a.repeat(9))))
    def pair(left,right,radix):
        return emit('combine',emit('affine',left,radix,0),right)
    def switch(left,right):
        return emit('gather',emit('combine',left,right),(0,1,0))
    token=emit('input')
    old=emit('read',0)
    emit('constant',0)
    one=emit('constant',1)
    a=lookup(p)
    if s[0]<2:
        hold=lookup(np.arange(13)==0)
        current=emit('select',emit('compare',hold,one),old,a)
    else:
        m=lookup(f)
        if s[0]==3:
            latch=emit('read',1)
            m=switch(m,latch)
            emit('write',1,switch(lookup(c),latch))
        side=emit('compare',m,one)
        left=emit('select',side,a,old)
        right=emit('select',side,old,a)
        current=emit('gather',pair(left,right,24),tuple(MUL.ravel().tolist()))
    emit('write',0,current)
    base=emit('affine',current,9,0)
    axis=emit('gather',token,tuple(range(9))*13)
    out=emit('gather',emit('combine',base,axis),tuple(PROJ.ravel().tolist()))
    return binary(dict(initial=[0]*(1+int(s[0]==3)),nodes=list(nodes),out=out)).decode()
