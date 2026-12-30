"""Infer relative signs of possible terminal responses. No absolute bits in export."""
from collections import Counter
from dataclasses import dataclass
from .graph import Program,check


class Limit(Exception):
    """Partial traversal cannot justify a complete representation."""

    def __init__(self,kind,seen):
        super().__init__(kind)
        self.kind=kind
        self.seen=dict(seen)


def minimal(edges):
    """Smallest deterministic presentation of a reachable edge emission process."""
    color=[0]*len(edges)
    while True:
        classes={}
        next_color=[]
        for row in edges:
            key=tuple((e,color[j]) for e,j in row)
            next_color.append(classes.setdefault(key,len(classes)))
        if color==next_color:
            break
        color=next_color
    first=[color.index(k) for k in range(len(classes))]
    nodes=[0]
    index={0:0}
    out=[]
    for k in nodes:
        row=[]
        for e,j in edges[first[k]]:
            if color[j] not in index:
                index[color[j]]=len(nodes)
                nodes.append(color[j])
            row.append((e,index[color[j]]))
        out.append(tuple(row))
    return tuple(out)


def normalize(a,table,labels):
    s=len(labels)
    check(1<=s<=64 and len(table)==a*s)
    check(all(type(x) is int and 0<=x<s for x in table))
    check(all(type(y) is int and y in (0,1) for y in labels))
    # Normalization for de-duplicating explanations. The current bit of
    # reset matters only if a positive-length word can reach it.
    base=labels[table[0]]
    return minimal([tuple((labels[j]^base,j) for j in table[i:i+a])
                    for i in range(0,len(table),a)])


@dataclass(frozen=True)
class Representation:
    letters:int
    slots:int
    # Each edge stores the emitted relation code and the next state.
    edges:tuple

    def __post_init__(self):
        a,k,s=self.letters,self.slots,len(self.edges)
        check(type(a) is int and 1<=a<=64 and type(k) is int and 1<=k<=256)
        check(1<=s<=256 and a*s<=16384 and all(len(row)==a for row in self.edges))
        for row in self.edges:
            for tag,j in row:
                check(type(tag) is int and 0<=tag<2*k and type(j) is int and 0<=j<s)

    def dump(self):
        edge=[z for row in self.edges for z in row]
        ops=[['input'],['read',0],['affine',1,self.letters,0],['combine',0,2],
             ['gather',3,[p[0] for p in edge]],['gather',3,[p[1] for p in edge]],
             ['write',0,5]]
        return Program(dict(initial=[0],nodes=ops,out=4)).dump()

    def change(self,slot,how):
        check(type(slot) is int and 0<=slot<self.slots and how in ('invert','erase'))
        def edit(tag):
            if tag//2!=slot:
                return tag
            return tag^1 if how=='invert' else tag&~1
        return Representation(self.letters,self.slots,
                tuple(tuple((edit(tag),j) for tag,j in row) for row in self.edges))


def compile_relation(letters,alternatives,*,signed=True,state_cap=16,slot_cap=16,
                     work_cap=1_000_000,source_cap=4096):
    """Make a single edge program from a finite set of possible behaviors.

    Each alternative is (flat state-major update, decoder bits), reset zero.
    Caps charge source cells and component transition lookups. Normalize
    each source separately. Distinct tuples of minimal source states have
    different positive futures under at least one component.
    """
    a=letters
    check(type(a) is int and 1<=a<=64 and type(signed) is bool)
    for value,bound in [(state_cap,256),(slot_cap,256),(source_cap,4096),(work_cap,10**8)]:
        check(type(value) is int and 1<=value<=bound)
    work=Counter()
    def spend(amount):
        if work['work']+amount>work_cap:
            raise Limit('work',work)
        work['work']+=amount
    generators=set()
    for t,y in alternatives:
        work['received']+=1
        if work['received']>source_cap:
            raise Limit('sources',work)
        spend(len(t))
        generators.add(normalize(a,t,y))
    check(len(generators)>0)
    generators=sorted(generators)
    work['distinct']=len(generators)
    queue=[(0,)*len(generators)]
    names={queue[0]:0}
    slots={}
    rows=[]
    for state in queue:
        edges=[]
        for x in range(a):
            spend(len(state))
            transition=[g[j][x] for g,j in zip(generators,state,strict=True)]
            column=bytes(t[0] for t in transition)
            future=tuple(t[1] for t in transition)
            if column not in slots:
                idx=work['slots']
                work['slots']+=1
                if idx>=slot_cap:
                    raise Limit('slots',work)
                slots[column]=2*idx
                if signed:
                    slots[bytes(v^1 for v in column)]=2*idx+1
            if future not in names:
                work['states']=len(queue)+1
                if len(queue)>=state_cap:
                    raise Limit('states',work)
                names[future]=len(queue)
                queue.append(future)
            edges.append((slots[column],names[future]))
            work['edges']+=1
        rows.append(tuple(edges))
    result=minimal(rows)
    check(len(result)==len(rows))
    graph=Representation(a,work['slots'],result)
    work['states']=len(result)
    work['bytes']=len(graph.dump().encode())
    return graph,dict(work)


def head_from_zero(raw,slots,rows):
    vm=Program.load(raw)
    check(vm.dump()==raw and type(slots) is int and 1<=slots<=256)
    check(len(vm.ops)==7 and vm.ops[2][0]=='affine' and
          vm.ops[4][0]=='gather' and vm.ops[5][0]=='gather')
    a=vm.ops[2][2]
    codes,targets=vm.ops[4][2],vm.ops[5][2]
    check(1<=a<=64 and len(codes)==len(targets) and len(codes)%a==0)
    edges=tuple(zip(codes,targets,strict=True))
    graph=Representation(a,slots,tuple(edges[i:i+a] for i in range(0,len(edges),a)))
    check(graph.dump()==raw and slots==1+max(codes)//2)
    votes=[0]*slots
    seen=[0]*slots
    for w,y in rows:
        check(type(y) is int and y in (0,1) and len(w)>0)
        check(all(type(x) is int and 0<=x<a for x in w))
        tag=vm.run(w)[-1]
        check(0<=tag<2*slots)
        votes[tag//2]+=2*(y^(tag&1))-1
        seen[tag//2]+=1
    return [int(x>0) for x in votes],seen


def read(tag,head):
    check(type(tag) is int and 0<=tag<2*len(head))
    return head[tag//2]^(tag&1)
