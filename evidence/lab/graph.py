"""D01. Typed finite programs. Integer data, Boolean conditions and delayed stores.
No dynamic code evaluation, imports by the graph, domain names or host callbacks.
"""
import json
import sys


def check(ok):
    if not ok:
        raise ValueError('invalid program or data')


def integer(x):
    check(type(x) is int and -(1<<31)<=x<1<<31)
    return x


def index(i,n):
    check(0<=integer(i)<n)
    return i


class Program:
    def __init__(self,obj):
        check(type(obj) is dict and set(obj)=={'initial','nodes','out'})
        initial,nodes=obj['initial'],obj['nodes']
        check(type(initial) is list and len(initial)<=32)
        check(type(nodes) is list and 0<len(nodes)<=256)
        self.initial=tuple(map(integer,initial))
        types=[]
        ops=[]
        stores=set()
        charge=0
        def arg(j,kind=int):
            check(types[index(j,len(types))] is kind)
        def cell(j):
            return index(j,len(initial))
        for node in nodes:
            check(type(node) is list and 1<=len(node)<=5 and type(node[0]) is str)
            op,*a=node
            kind=int
            charge+=1
            if op=='input' and not a:
                pass
            elif op=='read' and len(a)==1:
                cell(a[0])
            elif op=='constant' and len(a)==1:
                integer(a[0])
            elif op=='write' and len(a)==2:
                j=cell(a[0])
                check(j not in stores)
                stores.add(j)
                arg(a[1])
                kind=None
            elif op in ('combine','compare') and len(a)==2:
                arg(a[0])
                arg(a[1])
                kind=bool if op=='compare' else int
            elif op=='select' and len(a)==3:
                arg(a[0],bool)
                arg(a[1])
                arg(a[2])
            elif op=='gather' and len(a)==2:
                arg(a[0])
                check(type(a[1]) is list and 1<=len(a[1])<=16384)
                a[1]=tuple(map(integer,a[1]))
                charge+=len(a[1])
            elif (op=='affine' and len(a)==3) or (op=='repeat' and len(a)==4):
                arg(a[0])
                integer(a[1])
                integer(a[2])
                if op=='repeat':
                    check(1<=integer(a[3])<=32)
                    charge+=a[3]
            else:
                raise ValueError('unknown operation or arity')
            check(charge<=65536)
            ops.append((op,*a))
            types.append(kind)
        arg(obj['out'])
        self.ops=tuple(ops)
        self.out=obj['out']

    def dump(self):
        return json.dumps(dict(initial=self.initial,nodes=self.ops,out=self.out),
                          separators=(',',':'),sort_keys=True)

    @classmethod
    def load(cls,s):
        check(type(s) is str and len(s)<=1000000)
        return cls(json.loads(s))

    def step(self,state,x):
        check(type(state) is tuple and len(state)==len(self.initial))
        future=list(map(integer,state))
        integer(x)
        v=[]
        for op,*a in self.ops:
            if op=='input':
                y=x
            elif op=='constant':
                y=a[0]
            elif op=='read':
                y=state[a[0]]
            elif op=='write':
                future[a[0]]=v[a[1]]
                y=None
            elif op=='compare':
                y=v[a[0]]==v[a[1]]
            elif op=='select':
                y=v[a[1] if v[a[0]] else a[2]]
            elif op=='combine':
                y=integer(v[a[0]]+v[a[1]])
            elif op=='gather':
                y=a[1][index(v[a[0]],len(a[1]))]
            else:
                check(op in ('affine','repeat'))
                y=v[a[0]]
                for _ in range(1 if op=='affine' else a[3]):
                    y=integer(y*a[1]+a[2])
            v.append(y)
        return tuple(future),v[self.out]

    def run(self,inputs):
        check(type(inputs) in (tuple,list) and len(inputs)<=4096)
        state=self.initial
        outputs=[]
        for x in inputs:
            state,y=self.step(state,x)
            outputs.append(y)
        return outputs


if __name__=='__main__':
    raw,inputs=json.load(sys.stdin)
    print(json.dumps(Program.load(raw).run(inputs)))
