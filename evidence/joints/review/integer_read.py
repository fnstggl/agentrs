"""Typed integer D01 readback for terminal bit programs."""
import json
from functools import lru_cache
import numpy as np

if __package__:
    from .setting import require,canonical,validate
else:
    from setting import require,canonical,validate


# Argument classes are integer literal, cell, previous value, comparison and table.
ARGS={'input':'','read':'c','constant':'i','write':'cv','gather':'vt','select':'bvv',
      'affine':'vii','repeat':'viii','combine':'vv','compare':'vv'}


def literal(z):
    return type(z) is int and -(1<<31)<=z<1<<31


def fits(a):
    require(np.min(a)>=-(1<<31) and np.max(a)<1<<31,'arithmetic')
    return a


class Interpreter:
    def __init__(self,raw):
        require(type(raw) is str and len(raw)<=10**6,'program size')
        obj=json.loads(raw)
        require(type(obj) is dict and set(obj)=={'nodes','out','initial'} and
                canonical(obj)==raw.encode(),'canonical bytes')
        init=obj['initial']
        nodes=obj['nodes']
        require(type(init) is list and len(init)<=32 and all(map(literal,init)),'state')
        require(type(nodes) is list and 1<=len(nodes)<=256,'instructions')
        self.initial=np.array(init,np.int64)
        self.instructions=[]
        self.output=obj['out']
        types=[]
        lookup=[]
        loops=0
        self.writes={}
        for node in nodes:
            require(type(node) is list and node and type(node[0]) is str and node[0] in ARGS,'opcode')
            op,*args=node
            require(len(args)==len(ARGS[op]),'arity')
            for j,(kind,a) in enumerate(zip(ARGS[op],args)):
                if kind=='i':
                    require(literal(a),'constant')
                elif kind=='c':
                    require(literal(a) and 0<=a<len(init),'register')
                elif kind=='t':
                    require(type(a) is list and 1<=len(a)<=16384 and all(map(literal,a)),'table')
                    lookup.append(len(a))
                    args[j]=np.array(a,np.int64)
                else:
                    require(literal(a) and 0<=a<len(types) and types[a]==kind,'reference')
            if op=='write':
                require(args[0] not in self.writes,'duplicate store')
                self.writes[args[0]]=args[1]
            elif op=='repeat':
                require(1<=args[3]<=32,'repeat limit')
                loops+=args[3]
            self.instructions.append((op,args))
            types.append({'compare':'b','write':None}.get(op,'v'))
        require(literal(self.output) and 0<=self.output<len(types) and types[self.output]=='v','terminal')
        charge=len(nodes)+sum(lookup)+loops
        require(charge<=65536,'charge')
        self.cost=dict(nodes=len(nodes),cells=len(init),bytes=len(raw),charge=charge,
                       tables=len(lookup),entries=sum(lookup),longest=max(lookup,default=0))

    def step(self,x,slots):
        values=[]
        for op,a in self.instructions:
            if op=='input':
                val=x
            elif op=='constant':
                val=a[0]
            elif op=='read':
                val=slots[a[0]]
            elif op=='gather':
                indices=values[a[0]]
                require(np.min(indices)>=0 and np.max(indices)<len(a[1]),'lookup')
                val=a[1][indices]
            elif op=='compare':
                val=values[a[0]]==values[a[1]]
            elif op=='select':
                val=np.where(values[a[0]],values[a[1]],values[a[2]])
            elif op=='combine':
                val=fits(values[a[0]]+values[a[1]])
            elif op in ('affine','repeat'):
                val=values[a[0]]
                for _ in range(a[3] if op=='repeat' else 1):
                    val=fits(val*a[1]+a[2])
            elif op=='write':
                val=None
            values.append(val)
        # Resolve stores only after all values are final, so a later read of
        # an address written on this tick still observes its prior contents.
        next_state=list(slots)
        for k,p in self.writes.items():
            next_state[k]=values[p]
        return next_state,values[self.output]

    def run(self,words):
        lengths=np.array([len(w) for w in words],np.int64)
        require(len(words)>0,'batch')
        data=np.full((lengths.max()+1,len(words)),88,dtype=np.int64)
        for col,w in enumerate(words):
            validate(list(w),10)
            data[:len(w),col]=w
        result=np.empty(len(words),np.int64)
        state=list(self.initial)
        for n,x in enumerate(data):
            state,answer=self.step(x,state)
            selected=lengths==n
            result[selected]=np.broadcast_to(answer,x.shape)[selected]
        require(np.all((result==0)|(result==1)),'binary result')
        return result.tolist()


@lru_cache(maxsize=1024)
def evaluate(raw,words):
    program=Interpreter(raw)
    return program.run(words),program.cost
