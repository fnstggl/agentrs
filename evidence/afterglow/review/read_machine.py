"""D01 validator, integer batch executor and compositional transition check."""
import json
import numpy as np
if __package__:
    from .read_world import binary,fields,pack,require,sha,signal
else:
    from read_world import binary,fields,pack,require,sha,signal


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

    def step(self,x,state,proof=None):
        """Vectorized D01 semantics, optionally track dependencies per phase."""
        values=[]
        dependency=[]
        for node in self.ops:
            op,*p=node
            dep=0
            if op=='write':
                v=None
            elif op=='read':
                dep=1<<p[0]
                v=state[p[0]]
            elif op=='constant':
                v=np.full_like(x,p[0])
            elif op=='input':
                v=x
            elif op in ('combine','compare'):
                a,b=p
                dep=dependency[a]|dependency[b]
                v=(values[a]==values[b]) if op=='compare' else safe(values[a]+values[b])
            elif op=='select':
                a,b,c=p
                condition=values[a]
                if not dependency[a] and (condition.all() or not condition.any()):
                    j=b if condition[0] else c
                    dep=dependency[j]
                    v=values[j]
                else:
                    dep=dependency[a]|dependency[b]|dependency[c]
                    v=np.where(condition,values[b],values[c])
            elif op=='gather':
                a,options=p
                dep=dependency[a]
                u=values[a]
                require(u.min()>=0 and u.max()<len(options),'gather range')
                v=options[u]
            else:
                a,w,b,count=p
                dep=dependency[a]
                v=values[a]
                for _ in range(count):
                    v=safe(v*w+b)
            if proof is not None and dep:
                if proof['phase']=='drive' or dep>=32:
                    require(dep.bit_count()==1 or dep in proof['allow'],'state coupling')
                elif dep.bit_count()>1:
                    require(op=='combine' or (op=='select' and not dependency[p[0]]),
                            'non-additive read path')
                    # Responses to independent changes from the all-zero board
                    # determine the exact range of every additive intermediate.
                    a=v.reshape(32,-1)[:,:1+8*self.n]
                    neutral=a[:,0]
                    delta=(a[:,1:]-neutral[:,None]).reshape(32,self.n,8)
                    safe(neutral+np.minimum(0,delta.min(2)).sum(1))
                    safe(neutral+np.maximum(0,delta.max(2)).sum(1))
            dependency.append(dep)
            values.append(v)
        nxt=np.stack([values[self.stores[j]] if j in self.stores else state[j] for j in range(self.n)])
        if proof is not None and proof['phase']=='drive':
            masks=proof['allow']+[1<<j for j in range(self.n-5)]
            for j,mask in enumerate(masks):
                d=dependency[self.stores[j]] if j in self.stores else 1<<j
                require((d&mask)==d,'unrelated state')
        if proof is not None and proof['phase']=='read':
            require(dependency[self.out]<32,'older leak into meter')
            for j,b in self.stores.items():
                require(dependency[b]==1<<j,'meter state')
        return nxt,values[self.out]

    def proof(self,s):
        p,a,r=fields(s)
        n=self.n
        require(n==(10 if s[0]==3 else 5) and self.q==[0]*n,'reset')
        allowed=[(1<<j)|(1<<(5+int(r[j])) if len(r) else 0)for j in range(5)]
        # All drives for all admitted pairs of history levels in parallel.
        z,t,v=np.indices((256,9,9 if n==10 else 1)).reshape(3,-1)
        state=np.stack([t]*5+[v]*(n-5))
        cells,y=self.step(z,state,dict(phase='drive',allow=allowed))
        require((y==0).all(),'drive disclosure')
        h=(t+v+1)//2 if len(r) else t
        bits=(z[:,None]>>p[z//32])&1
        rates=a[z//32]
        true=((4-rates)*h[:,None]+8*rates*bits+2)//4
        require(np.array_equal(cells[:5],true.T),'drive')
        if n==10:
            require(np.array_equal(cells[5:],state[:5]),'second lag')
        before=np.zeros((n,1+8*n),dtype='i8')
        for i in range(n):
            before[i,1+8*i:9+8*i]=np.arange(1,9)
        if n==10:
            t,v=np.indices((9,9)).reshape(2,-1)
            before=np.hstack([before,np.stack([t]*5+[v]*5)])
        state=np.tile(before,32)
        masks=np.repeat(np.arange(32),before.shape[1])
        cells,y=self.step(masks+256,state,dict(phase='read',allow=allowed))
        require(np.array_equal(state,cells),'meter wrote state')
        require(np.array_equal(y,(state[:5]*((masks>>np.arange(5)[:,None])&1)).sum(0)),'meter')
        return len(z),len(y)

    def release(self,x,goals,s):
        orders=[np.asarray(x),*goals]
        a=np.vstack([np.pad(w,((0,0),(0,16-w.shape[1])))for w in orders])
        state=np.zeros((self.n,len(a)),dtype='i8')
        v,z=signal(s,a)
        for i,row in enumerate(pack(a).T):
            state,y=self.step(row,state)
            j=i//2
            require(np.array_equal(state.T,z[:,j]),'state')
            if i%2:
                require(np.array_equal(y,v[:,j]),'meter')
            else:
                require((y==0).all(),'drive')
        return v[:len(x),:6],np.r_[v[len(x):len(x)+64,:12].ravel(),v[len(x)+64:].ravel()]


def lower(spec):
    """Rebuild the canonical DAG using the pattern of disjoint fixture bytes."""
    p,a,r=fields(spec)
    nodes={}
    def emit(*v):
        return nodes.setdefault(v,len(nodes))
    def store(j,value):
        emit('write',j,emit('select',drive,value,emit('read',j)))
    def gate(values):
        return emit('compare',emit('gather',src,tuple(values)),one)
    src=emit('input')
    zero=emit('constant',0)
    one=emit('constant',1)
    drive=gate([1]*256+[0]*32)
    out=zero
    step=tuple((2+8*bit*rate+h*(4-rate))//4
               for rate in range(1,4) for bit in range(2) for h in range(9))
    for j in range(5):
        old=emit('read',j)
        bits=tuple(int(x>>p[x//32,j])&1 for x in range(256))+(0,)*32
        bit=emit('gather',src,bits)
        if spec[0]<2:
            value=emit('affine',bit,8,0)
        else:
            history=old
            if len(r):
                prev=emit('read',5+int(r[j]))
                both=emit('combine',old,prev)
                history=emit('gather',both,tuple((t+1)//2 for t in range(17)))
                store(5+j,old)
            stride=tuple(18*(int(v)-1) for v in a[:,j] for _ in range(32))+(0,)*32
            field=emit('gather',src,stride)
            field=emit('combine',field,emit('affine',bit,9,0))
            value=emit('gather',emit('combine',field,history),step)
        store(j,value)
        active=gate([0]*256+[(x>>j)&1 for x in range(32)])
        out=emit('combine',out,emit('select',active,old,zero))
    return binary(dict(initial=[0]*(10 if len(r) else 5),nodes=list(nodes),out=out)).decode()
