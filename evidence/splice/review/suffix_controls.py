"""Constructive D01 controls and a single-wire symbolic readback."""
from lab.graph import Program


def need(ok,message):
    if not ok:
        raise ValueError(message)


def addressed(m):
    """Rotating bits at relative offsets from a numerical address.

    Event 0 moves forward, 1 toggles the current bit and 2 probes it.
    The all-zero response has tag 0, addressed one-hot i has tag 2(i+1).
    """
    need(type(m) is int and 3<=m<=15,"address count")
    ops = []
    def emit(*op):
        ops.append(list(op))
        return len(ops)-1
    token = emit("input")
    addr = emit("read",0)
    zero,one,two = [emit("constant",i) for i in range(3)]
    advance,toggle,probe = [emit("compare",token,c) for c in (zero,one,two)]
    moved = emit("gather",addr,[*range(1,m),0])
    emit("write",0,emit("select",advance,moved,addr))
    lane = [emit("read",1+i) for i in range(m)]
    active = emit("compare",lane[0],one)
    tag = emit("affine",addr,2,2)
    out = emit("select",probe,emit("select",active,tag,zero),zero)
    flipped = emit("affine",lane[0],-1,1)
    selected = emit("select",toggle,flipped,lane[0])
    for i in range(m):
        same = lane[i] if i else selected
        emit("write",1+i,emit("select",advance,lane[(i+1)%m],same))
    return Program(dict(nodes=ops,out=out,initial=[0]*(m+1)))


def reverse_source(n=7):
    """A cycle and a map sending 0 to 1, with an alternating decoder."""
    table = [v for i in range(n) for v in ((i+1)%n, i if i else 1)]
    return table,[i%2 for i in range(n)]


def reverse_flat(anchored=False):
    """Forward D01 control. The sign is relative to the first one-letter output."""
    op,decoder = reverse_source()
    orientation = decoder[op[0]]
    relative = [(decoder[v]^orientation)<<int(anchored) for v in op]
    nodes = [["input"],["read",0],["affine",1,2,0],["combine",0,2],
             ["gather",3,op],["gather",3,relative],["write",0,4]]
    return Program(dict(nodes=nodes,initial=[0],out=5))


def literal(x):
    return (-1,(x,))


def wire(i,n):
    return (i,tuple(range(n)))


def lift(fn,*values):
    variables = {x for x,items in values if x>=0}
    need(len(variables)<=1,"unexpected dependence on two variable wires")
    if not variables:
        return literal(fn(*(xs[0] for x,xs in values)))
    name = next(iter(variables))
    size = next(len(xs) for x,xs in values if x==name)
    table = tuple(fn(*(xs[0 if x<0 else j] for x,xs in values)) for j in range(size))
    return (name,table) if len(set(table))>1 else literal(table[0])


def symbolic(vm,event,state):
    """Evaluate supported straight-line programs on independent channel symbols.

    Each expression must reduce to a literal or a function of one channel
    once the event and any explicitly enumerated control address are fixed.
    No joint register-state space is built.
    """
    old = tuple(state)
    after = list(state)
    values = []
    for name,*args in vm.ops:
        if name=="input":
            val = literal(event)
        elif name=="constant":
            val = literal(args[0])
        elif name=="read":
            val = old[args[0]]
        elif name=="write":
            after[args[0]] = values[args[1]]
            val = None
        elif name=="gather":
            index,table = args
            need(all(0<=i<len(table) for i in values[index][1]),"gather range")
            val = lift(table.__getitem__, values[index])
        elif name=="compare":
            val = lift(lambda x,y:x==y,*(values[j] for j in args))
        elif name=="select":
            cond,yes,no = (values[j] for j in args)
            if cond[0]<0:
                val = yes if cond[1][0] else no
            else:
                val = lift(lambda x,y,z:y if x else z,cond,yes,no)
        elif name=="affine":
            i,a,b = args
            val = lift(lambda x:a*x+b,values[i])
        elif name=="combine":
            val = lift(lambda x,y:x+y,*(values[j] for j in args))
        else:
            raise ValueError(name)
        values.append(val)
    return tuple(after),values[vm.out]


def check_addressed(m,program):
    raw = program.dump()
    vm = Program.load(raw)
    need(vm.dump()==raw and vm.initial==(0,)*(m+1),"addressed serialization")
    lanes = [wire(i+1,2) for i in range(m)]
    for r in range(m):
        for x in range(3):
            state = [literal(r),*lanes]
            changed = lanes.copy()
            if x==0:
                changed = lanes[1:]+lanes[:1]
            if x==1:
                changed[0] = (1,(1,0))
            tag = (1,(0,2*(r+1))) if x==2 else literal(0)
            after = (literal((r+int(x==0))%m),*changed)
            need(symbolic(vm,x,state)==(after,tag),"addressed transition")
    return len(vm.ops)


def check_reverse(program,anchored=False):
    vm = Program.load(program.dump())
    need(vm.initial==(0,) and len(vm.ops)==7,"flat initial state")
    op,bits = reverse_source()
    for i in range(7):
        for x in range(2):
            v = op[2*i+x]
            need(vm.step((i,),x)==((v,),(bits[v]^bits[op[0]])<<int(anchored)),"flat transition")
    return len(vm.ops)
