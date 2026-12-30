"""Lower a bounded row computation into an ordinary D01 integer program."""
from lab.graph import Program, check

WIDTH = 16
HORIZON = 24
# Number of distinct key and flag columns, excluding the observed flag.
ARITY = {'keep':(0,0), 'invert':(0,0), 'wire':(0,1), 'status':(4,3), 'balance':(5,4)}


def validate(spec):
    check(type(spec) in (tuple,list) and len(spec)>0 and type(spec[0]) is str)
    check(spec[0] in ARITY)
    n,m = ARITY[spec[0]]
    check(len(spec)==1+n+m)
    keys,flags = spec[1:n+1],spec[n+1:]
    check(all(type(j) is int and 0<=j<8 for j in keys))
    check(all(type(j) is int and 1<=j<8 for j in flags))
    check(len(set(keys))==n and len(set(flags))==m)
    return spec[0],keys,flags


def flatten(rows):
    """Check framing before Program.run, which has no end-of-stream event."""
    check(type(rows) in (tuple,list) and 1<=len(rows)<=HORIZON)
    stream = []
    for row in rows:
        check(type(row) in (tuple,list) and len(row)==WIDTH)
        for i,x in enumerate(row):
            check(type(x) is int and 0<=x<(4 if i<8 else 2))
            stream.append(x)
    return stream


class Emitter:
    """Node references and cell numbers are local to one graph."""
    def __init__(self):
        self.nodes = []
        self.initial = []
        self.cache = {}

    def node(self,op,*args):
        # Reads always see the old state, even after a pending write.
        check(all(type(a) is int for a in (args[:1] if op=='gather' else args)))
        key = (op,*args)
        if op!='write' and key in self.cache:
            return self.cache[key]
        index = len(self.nodes)
        self.nodes.append([op,*args])
        if op!='write':
            self.cache[key] = index
        return index

    def literal(self,x):
        return self.node('constant',x)

    def gather(self,ref,values):
        table = tuple(values)
        check(all(type(a) is int for a in table))
        return self.node('gather',ref,table)

    def cell(self,value=0):
        index = len(self.initial)
        self.initial.append(value)
        return index

    def read(self,cell):
        return self.node('read',cell)

    def write(self,cell,ref):
        self.node('write',cell,ref)

    def eq(self,left,right):
        return self.node('compare',left,right)

    def choose(self,test,yes,no):
        return self.node('select',test,yes,no)

    def add(self,left,right):
        return self.node('combine',left,right)

    def clock(self,width):
        cell = self.cell()
        phase = self.read(cell)
        self.write(cell,self.gather(phase,(*range(1,width),0)))
        return phase,self.eq(phase,self.literal(width-1))

    def latch(self,when,value):
        cell = self.cell()
        old = self.read(cell)
        self.write(cell,self.choose(when,value,old))
        return old

    def bank(self,values):
        return tuple(self.cell(i) for i in values)

    def load(self,cells,address):
        """Multiplex a bounded, in-range address."""
        result = self.read(cells[0])
        for k,cell in enumerate(cells[1:],1):
            result = self.choose(self.eq(address,self.literal(k)),self.read(cell),result)
        return result

    def store(self,cells,address,value):
        """Out-of-range addresses disable the store."""
        for k,cell in enumerate(cells):
            hit = self.eq(address,self.literal(k))
            self.write(cell,self.choose(hit,value,self.read(cell)))

    def accumulate(self,cells,reset,address,delta):
        """A reset applies before addition, even if both select the same cell."""
        for k,cell in enumerate(cells):
            key = self.literal(k)
            start = self.choose(self.eq(reset,key),self.literal(0),self.read(cell))
            self.write(cell,self.choose(self.eq(address,key),self.add(start,delta),start))

    def finish(self,out):
        nodes = []
        for node in self.nodes:
            nodes.append(['gather',node[1],list(node[2])] if node[0]=='gather' else node.copy())
        return Program(dict(initial=self.initial.copy(),nodes=nodes,out=out))


def build(spec):
    """Emit one graph. Take run(flatten(rows))[15::16] as the raw bit trace."""
    op,keys,flags = validate(spec)
    e = Emitter()
    zero,one = e.literal(0),e.literal(1)
    phase,end = e.clock(WIDTH)
    # Check the two token alphabets before latching any field. The first
    # gather also rejects negative flag inputs before the offset is added.
    x = e.gather(e.node('input'),range(4))
    offset = e.gather(phase,[0]*8+[4]*8)
    token = e.gather(e.add(x,offset),(0,1,2,3,0,1))

    def field(j):
        if j==WIDTH-1:
            return token
        return e.latch(e.eq(phase,e.literal(j)),token)

    def destination(key,enable):
        return e.choose(end,e.choose(e.eq(enable,one),key,e.literal(-1)),e.literal(-1))

    if op=='wire':
        result = field(8+flags[0])
    else:
        observed = field(8)
        if op=='keep':
            result = observed
        elif op=='invert':
            result = e.node('affine',observed,-1,1)
        else:
            q,p,a,b,*c = map(field,keys)
            f,g,w,*u = (field(8+j) for j in flags)
            routing = e.bank(range(4))
            data = e.bank([0]*4)
            address = e.load(routing,q)
            old = e.load(data,address)
            e.store(routing,destination(p,f),a)
            if op=='status':
                bit = old
                e.store(data,destination(b,g),w)
            else:
                delta = e.add(w,e.node('affine',u[0],-1,0))
                e.accumulate(data,destination(c[0],g),e.choose(end,b,e.literal(-1)),delta)
                shifted = e.node('affine',old,1,HORIZON)
                bit = e.gather(shifted,[0]*(HORIZON+1)+[1]*HORIZON)
            result = e.choose(e.eq(observed,bit),zero,one)
    return e.finish(e.choose(end,result,zero))
