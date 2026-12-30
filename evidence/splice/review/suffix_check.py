"""Independent componentwise verification. No Cartesian traversal or assessment data."""
from collections import Counter
from hashlib import sha256
from heapq import heapify, heappop, heappush
import json
from random import Random

from lab import continuations
from lab.graph import Program
from lab.polarity import Limit
from splice.review.polarity_check import rotating
if __package__:
    from . import suffix_controls as ctrl
else:
    import suffix_controls as ctrl
need = ctrl.need


def reply(a,op,out,word,state=0):
    for event in word:
        state = op[a*state+event]
    return out[state]


def reachable(a,op):
    seen = [0]
    for i in seen:
        for x in range(a):
            j = op[a*i+x]
            if j not in seen:
                seen.append(j)
    return seen


def key(bits):
    return tuple(x^bits[0] for x in bits)


class Certificate:
    """Use the given, unminimized responders. Directly run each entire suffix
    on the reachable states of each component, without advancing a product."""
    def __init__(self,a,family):
        self.a = a
        self.raw = [(op,out,reachable(a,op)) for op,out in family]
        self.ports,self.cells = {},{}
        self.words = []
        self.tests = []
        self.rules = {}
        self.trace = Counter()
        self.first_failure = None
        todo = [(1,(x,)) for x in range(a)]
        heapify(todo)
        while todo:
            size,q = heappop(todo)
            need(len(self.rules)<10000,"fixture inspection limit")
            self.trace["tests"] += 1
            parts = [tuple(reply(a,t,out,q,i) for i in states)
                     for t,out,states in self.raw]
            column = tuple(p[0] for p in parts)
            profile = tuple(x for p in parts for x in p)
            if key(column) not in self.ports:
                self.ports[key(column)] = (len(self.words),column[0])
                self.words.append(q)
                if len(self.words)>16 and self.first_failure is None:
                    self.first_failure = ("slots",self.trace["tests"])
            if all(len(set(part))==1 for part in parts):
                self.rules[q] = -1-self.tag(column)
                self.trace["literal"] += 1
                continue
            if key(profile) not in self.cells:
                slot = len(self.tests)
                self.cells[key(profile)] = (slot,profile[0])
                self.tests.append(q)
                if len(self.tests)>32 and self.first_failure is None:
                    self.first_failure = ("registers",self.trace["tests"])
                for x in range(a):
                    heappush(todo,(size+1,(x,)+q))
            else:
                self.trace["repeated"] += 1
            slot,origin = self.cells[key(profile)]
            self.rules[q] = 2*slot+(profile[0]^origin)
            self.trace["flipped"] += self.rules[q]&1

    def tag(self,column):
        i,base = self.ports[key(column)]
        return 2*i+(base^column[0])

    def output(self,word):
        return self.tag(tuple(reply(self.a,t,out,word) for t,out,_ in self.raw))

    def expected(self):
        groups = [(),*self.tests]
        rows = [tuple(self.rules[(x,)+q] for x in range(self.a)) for q in groups]
        return tuple(self.output(q) for q in self.tests),rows[0],tuple(rows[1:])


def symbolic_check(circuit,program):
    # A varying register ranges over all valid signed tags. Each selected
    # output expression depends on at most one variable for each event.
    domain = 2*circuit.slots
    state = tuple(ctrl.wire(i,domain) for i in range(len(circuit.initial)))
    def decode(rule):
        if rule<0:
            return ctrl.literal(-1-rule)
        return rule//2, tuple(t^(rule&1) for t in range(domain))
    need(circuit.initial==program.initial,"initial tags")
    for x,k in enumerate(circuit.emission):
        expected = tuple(decode(row[x]) for row in circuit.update)
        need(ctrl.symbolic(program,x,state)==(expected,decode(k)),"symbolic instruction check")


def compare(a,family):
    cert = Certificate(a,family)
    record = dict(registers=len(cert.tests),slots=len(cert.words),checked=len(cert.rules),
                  max_suffix=max(map(len,cert.rules)))
    try:
        circuit,tests,stats = continuations.exact(a,family)
    except Limit as error:
        need((error.kind,error.seen["tests"])==cert.first_failure,"wrong capacity result")
        record.update(limit=error.kind,stop=error.seen["tests"])
        return record,cert,None
    need(cert.first_failure is None and circuit.slots==len(cert.words),"missed capacity limit")
    need(tests==cert.tests,"canonical residual words")
    need((circuit.initial,circuit.emission,circuit.update)==cert.expected(),"residual equations")
    need(all(stats.get(k,0)==v for k,v in cert.trace.items()),"lookup count")
    need(stats["work"]==sum(len(t) for t,y in family)+stats["coordinates"]*len(cert.rules),
         "work accounting")
    raw = circuit.program().dump()
    vm = Program.load(raw)
    need(vm.dump()==raw and stats["bytes"]==len(raw.encode()),"canonical encoding")
    symbolic_check(circuit,vm)
    for q in cert.rules:
        need(vm.run(q)[-1]==cert.output(q),"D01 suffix output")
    record.update(nodes=len(vm.ops),sha256=sha256(raw.encode()).hexdigest())
    return record,cert,circuit


def rotation_rules(m,cert):
    # An independent analytic construction in the copy/flip/literal class.
    # Two tags for each relative address: the current probe and its value
    # after a toggle. Rotating permutes pairs. A toggle swaps the first pair.
    names = {}
    for i,q in enumerate(cert.tests):
        need(q[-1]==2,"nonconstant addressed test must end with a probe")
        shifts = q.count(0)%m
        cursor,neg = 0,0
        for x in q:
            if x==0:
                cursor = (cursor+1)%m
            elif x==1 and cursor==shifts:
                neg ^= 1
        names[shifts,neg] = i
    need(len(names)==2*m,"rotating pairs")
    init,emit,updates = cert.expected()
    need(emit==(-1,-1,2*names[0,0]),"addressed emission")
    for (j,b),i in names.items():
        need(init[i]==2*(j+1)*b,"rotating initialization")
        nxt = (names[(j+1)%m,b],names[j,b^int(j==0)],i)
        need(updates[i]==tuple(2*v for v in nxt),"rotating copy equations")


def rotations():
    results = {}
    for m in range(3,17):
        measured,cert,circuit = compare(3,rotating(m))
        need(len(cert.tests)==2*m and len(cert.words)==m+1,"addressed bound")
        need(bool(circuit)==(m<=15),"addressed cap")
        rotation_rules(m,cert)
        if circuit:
            direct = ctrl.addressed(m)
            nodes = ctrl.check_addressed(m,direct)
            for word in cert.rules:
                need(direct.run(word)[-1]==cert.output(word),"direct orientation")
            measured.update(direct_cells=len(direct.initial),direct_nodes=nodes,
                            direct_bytes=len(direct.dump().encode()),
                            direct_digest=sha256(direct.dump().encode()).hexdigest())
        measured["flat_states"] = m*2**m
        results[f"addressed-{m}"] = measured
    for m in range(3,8):
        measured,cert,circuit = compare(3,rotating(m,True))
        need(len(cert.tests)==len(cert.words)==2**(m-1),"broadcast bound")
        need(bool(circuit)==(m<=5),"broadcast cap")
        measured["flat_states"] = m*2**m
        results[f"broadcast-{m}"] = measured
    return results


def reverse():
    # No quotienting by complement for this independent reachability proof.
    op,labels = ctrl.reverse_source()
    masks = {sum(v<<i for i,v in enumerate(labels)):()}
    pending = list(masks)
    for current in pending:
        for x in range(2):
            predecessor = sum(((current>>op[2*i+x])&1)<<i for i in range(7))
            if predecessor not in masks:
                masks[predecessor] = (x,)+masks[current]
                pending.append(predecessor)
    # The initial alternating mask has the positive seven-cycle witness.
    masks[pending[0]] = (0,)*7
    need(set(masks)==set(range(128)),"full inverse image family")
    for value,suffix in masks.items():
        need(value==sum(reply(2,op,labels,suffix,i)<<i for i in range(7)),
             "reversed mask certificate")
    # Singleton tests distinguish all forward states.
    for i in range(7):
        need(reply(2,op,labels,masks[1<<i],i)==1,"positive distinguishing suffix")
    measured,cert,circuit = compare(2,[(op,labels)])
    need(circuit is None and len(cert.tests)==63 and len(cert.words)==1,"seven-state blow-up")
    flat = ctrl.reverse_flat()
    ctrl.check_reverse(flat)
    for q in masks.values():
        need(flat.run(q)[-1]==cert.output(q),"relative sign on forward control")
    # A second responder fixed at zero removes the common-sign equivalence
    # between opposite reverse masks while keeping the same forward states.
    anchored,other,failed = compare(2,[(op,labels),([0,0],[0])])
    need(failed is None and len(other.tests)==126 and len(other.words)==2,"anchored width")
    control = ctrl.reverse_flat(True)
    ctrl.check_reverse(control,True)
    for q in masks.values():
        need(control.run(q)[-1]==other.output(q),"anchored relation")
    anchored.update(flat_states=7,flat_nodes=len(control.ops),flat_registers=len(control.initial),
                    flat_bytes=len(control.dump().encode()),flat_digest=sha256(control.dump().encode()).hexdigest())
    measured.update(anchored=anchored,masks=len(masks),max_witness=max(map(len,masks.values())),
                    flat_states=7,flat_nodes=len(flat.ops),flat_registers=len(flat.initial),
                    flat_bytes=len(flat.dump().encode()),flat_digest=sha256(flat.dump().encode()).hexdigest())
    return measured


def finite():
    rng = Random("synthetic suffix checks")
    tally = Counter()
    for i in range(40):
        a = 2
        family = []
        for j in range(1+i%2):
            n = 2+(i+j)%2
            family.append(([rng.randrange(n) for _ in range(n*a)],[rng.randrange(2) for _ in range(n)]))
        original,cert,circuit = compare(a,family)
        # Append unreachable states, reorder, complement one source and add
        # an alias without changing the relative-equivalence structure.
        changed = [(t+[len(y)]*a,[v^int(j==0) for v in y]+[0]) for j,(t,y) in enumerate(family)]
        changed = list(reversed(changed))+[family[0]]
        copy,other,reissued = compare(a,changed)
        need(circuit==reissued and original==copy,"redundancy or complement drift")
        tally.update(fixtures=1, equations=len(cert.rules),inversions=cert.trace["flipped"],
                     zero_cells=int(not cert.tests))
    return dict(tally)


def main():
    return dict(reverse=reverse(),rotations=rotations(),synthetic=finite())


if __name__ == "__main__":
    print(json.dumps(main(),sort_keys=True,indent=2))
