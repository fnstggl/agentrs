"""Independent finite audit of the public routing reference and evidence costs."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from random import Random
import json

from lab import shuttle
from lab.graph import Program
from shuttle import device


def need(ok,label):
    if not ok:
        raise ValueError(label)


def fixtures():
    p = tuple(tuple((i+d)%8 for i in range(8)) for d in (1,3,5))
    yield "keep",("plain",p,-1,-1,0)
    yield "recode",("plain",p,-1,-1,1)
    for group in range(8):
        r = Random(194320+group)
        p = tuple(tuple(r.sample(range(8),8)) for _ in range(3))
        a,b = r.sample(range(3),2)
        c,y = r.randrange(8),r.randrange(2)
        yield (group,"plain"),("plain",p,-1,-1,y)
        yield (group,"memory"),("memory",p,a,b,y)
        yield (group,"load"),("load",p,a,c,y)


def pattern(n):
    return tuple(sum(1<<j for j in range(1<<n) if j>>i&1) for i in range(n))


BITS = pattern(8)
WIDE = pattern(9)
FULL = (1<<256)-1
WORDS = [q for n in range(1,5) for q in product(range(3),repeat=n)]
OPEN = ((0,(0,1,2,0)),(255,(0,1,2,0)))


def advance(spec,bits,x,domain):
    """Truth tables of each output, one bit for each possible initial state."""
    mode,p,k,c,_ = spec
    forward = tuple(bits[j] for j in p[x])
    if x==k:
        gate = bits[8 if mode=="memory" else c]
        reverse = [None]*8
        for j,i in enumerate(p[x]):
            reverse[i] = bits[j]
        forward = tuple((u & ~gate) | (v & gate) for u,v in zip(forward,reverse,strict=True))
    if mode=="memory":
        forward += (bits[8]^(domain if x==c else 0),)
    return forward


def profiles(spec):
    """Uncoded response to each short word on all 256 loads."""
    after = {(): BITS+((0,) if spec[0]=="memory" else ())}
    for w in WORDS:
        after[w] = advance(spec,after[w[:-1]],w[-1],FULL)
    return {w:b[0] for w,b in after.items()}


def symbolic(vm,old,inputs,domain):
    # Every connection holds a partition of the Boolean cube by output value.
    # Data, comparison and index operations follow the serialized opcodes.
    def literal(k):
        return {k:domain}
    def binary(bits):
        return {0:domain^bits,1:bits}
    future = list(old)
    wires = []
    for name,*args in vm.ops:
        if name=="read":
            out = binary(old[args[0]])
        elif name=="input":
            out = inputs
        elif name=="write":
            part = wires[args[1]]
            need(set(part)<={0,1},"nonbit store")
            future[args[0]] = part.get(1,0)
            out = {}
        elif name=="constant":
            out = literal(args[0])
        elif name=="gather":
            out = defaultdict(int)
            for k,select in wires[args[0]].items():
                need(0<=k<len(args[1]),"lookup")
                out[args[1][k]] |= select
        elif name=="compare":
            a,b = map(wires.__getitem__,args)
            out = binary(sum(v & b.get(k,0) for k,v in a.items()))
        elif name=="select":
            condition,a,b = map(wires.__getitem__,args)
            out = {k:(a.get(k,0)&condition.get(1,0))|(b.get(k,0)&condition.get(0,0))
                   for k in set(a)|set(b)}
        else:
            raise ValueError(name)
        wires.append(out)
    reply = wires[vm.out]
    need(set(reply)<={0,1},"nonbit emission")
    return tuple(future),reply.get(1,0)


def verify(spec,vm):
    wide = spec[0]=="memory"
    expected = WIDE if wide else BITS
    need(vm.initial==(0,)*len(expected),"initialization")
    state = vm.initial
    for mask in BITS:
        state,_ = symbolic(vm,state,{3:FULL^mask,4:mask},FULL)
    need(state==BITS+((0,) if wide else ()),"loading")
    for u in range(256):
        frame = tuple(3+int(bool(u&(1<<j))) for j in range(8))+(2,0,1)
        need(shuttle.frame(u,(2,0,1))==frame,"adapter")
    domain = (1<<(1<<len(expected)))-1
    for x in range(3):
        after = advance(spec,expected,x,domain)
        need(symbolic(vm,expected,{x:domain},domain)==(after,after[0]),"transition")
    raw = vm.dump().encode()
    return dict(cells=len(expected),nodes=len(vm.ops),checked=3*(1<<len(expected)),
                digest=sha256(raw).hexdigest(),size=len(raw))


def compile_checked(spec):
    raw = shuttle.compile_rule(spec).dump()
    need(raw==shuttle.compile_rule((*spec[:-1],1-spec[-1])).dump(),"coding leaked into VM")
    vm = Program.load(raw)
    need(vm.dump()==raw,"serialization")
    return vm,verify(spec,vm)


def plain_obstruction(columns):
    """Return first failure in a complete plain-permutation feasibility test."""
    source = {():0}
    implied = [dict() for _ in range(3)]
    for w in WORDS:
        mask = columns[w]
        if mask not in BITS:
            # In these fixtures there is a particularly short certificate.
            u = next(u for u in range(128) if ((mask>>u)^(mask>>(255-u)))&1==0)
            return "complements",[(u,w),(255-u,w)]
        source[w] = BITS.index(mask)
        key = source[w[1:]],source[w]
        for old,v in implied[w[0]].items():
            if (key[0]==old[0])^(key[1]==old[1]):
                needed = [v,v[1:],w,w[1:]]
                return "permutation",[(1<<source[q],q) for q in needed if q]
        implied[w[0]][key] = w
    return "feasible",[]


def pad(w):
    return w+(0,)*(4-len(w))


def proof(rows,kind,evidence):
    # Read only observed scalar responses and the known opening.
    seen = {(u,xs):ys for u,xs,ys in rows}
    code = seen[OPEN[0]][0]
    need(seen[OPEN[0]]==(code,)*4 and seen[OPEN[1]]==(1-code,)*4,"calibration")
    values = [seen[u,pad(w)][len(w)-1]^code for u,w in evidence]
    if kind=="complements":
        (a,v),(b,w) = evidence
        need(a^b==255 and v==w and values[0]==values[1],"self-duality witness")
    else:
        forced = {():0}
        for (u,w),y in zip(evidence,values,strict=True):
            need(u in {1<<i for i in range(8)} and y==1,"one-hot evidence")
            forced[w] = u.bit_length()-1
        need(any(v and w and v[0]==w[0] and v[1:] in forced and w[1:] in forced and
                 ((forced[v[1:]]==forced[w[1:]])^(forced[v]==forced[w]))
                 for v,w in product(forced,repeat=2)),"permutation witness")


def trial(spec,vm,queries,columns):
    submit,rows = device.port(spec)
    raw = vm.dump()
    for u,xs in queries:
        target = tuple((columns[xs[:j]]>>u&1)^spec[-1] for j in range(1,5))
        need(submit(u,xs)==target,"host reply")
        if len(rows) in (2,16,32):
            head = shuttle.fit(raw,rows)
            need(head==(spec[-1],1-spec[-1]),"cold fit")
            for a,w,y in rows:
                need(shuttle.infer(Program.load(raw),head,a,w)==y,"deployment")
    need(len(rows)==32 and [(u,w) for u,w,_ in rows]==queries,"repeat cost")
    try:
        submit(*OPEN[0])
    except ValueError:
        need(len(rows)==32,"cap mutation")
    else:
        raise ValueError("free excess trial")
    return rows


def difference(a,b):
    w = next((w for w in WORDS if a[w]!=b[w]),None)
    if not w:
        return None
    delta = a[w]^b[w]
    return (delta & -delta).bit_length()-1,w


def schedule(extras):
    prefix = list(OPEN)+[(u,pad(w)) for u,w in extras]
    need(len(prefix)<=16,"diagnostic exceeds initial budget")
    return (prefix*32)[:32]


def run():
    with open("shuttle/calibration.json",encoding="utf8") as handle:
        official = json.load(handle)
    need(device.OPENING==OPEN and len(official)==8,"scope")
    rules = dict(fixtures())
    compiled = {key:compile_checked(spec) for key,spec in rules.items()}
    columns = {key:profiles(spec) for key,spec in rules.items()}
    controls = {}
    for key in ("keep","recode"):
        vm,checked = compiled[key]
        rows = trial(rules[key],vm,schedule([(1,(0,))]),columns[key])
        controls[key] = dict(program=checked["digest"],head=shuttle.fit(vm.dump(),rows))
    need(controls["keep"]["program"]==controls["recode"]["program"],"recoding")
    summary = {}
    for g in range(8):
        archive = official[str(g)]
        n = {k:(g,k) for k in ("plain","memory","load")}
        for k,spec in device.cases(g).items():
            key = n.get(k,k)
            need(spec==rules[key] and compiled[key][1]==archive["programs"][k],"reference")
        local = {k:columns[key] for k,key in n.items()}
        mask,w = difference(columns["keep"],local["plain"])
        extra = [(mask,w)]
        checks = {}
        for k in n:
            reason,tests = plain_obstruction(local[k])
            need(reason==dict(plain="feasible",memory="permutation",load="complements")[k],"mechanism")
            if tests:
                checks[k] = dict(reason=reason,witness=tests,first=max(len(q) for _,q in tests))
                extra += tests
        declared = archive["witnesses"]
        for pair,item in declared.items():
            a,b = pair.split("-")
            u,xs,j = item["mask"],tuple(item["steps"]),item["at"]
            _,first = difference(local[a],local[b])
            need(j==len(first),"not shortest")
            for k,side in [(a,"left"),(b,"right")]:
                spec = rules[n[k]]
                expected = tuple((local[k][xs[:r]]>>u&1)^spec[-1] for r in range(1,5))
                need(tuple(item[side])==expected==device.operate(spec,u,xs),"contrast")
            need(item["left"][j-1]!=item["right"][j-1],"no separation")
        queries = schedule(extra)
        ledgers = {k:trial(rules[key],compiled[key][0],queries,local[k]) for k,key in n.items()}
        need(ledgers["plain"][:2]==ledgers["memory"][:2]==ledgers["load"][:2],"shared opening")
        need(len({tuple(rows[:16]) for rows in ledgers.values()})==3,"indistinguishable receipts")
        for k,case in checks.items():
            proof(ledgers[k][:16],case["reason"],case["witness"])
        errors = {}
        for k,rows in ledgers.items():
            record = {}
            for label,key in dict(n,installation="keep").items():
                vm = compiled[key][0]
                misses = []
                for depth in (16,32):
                    head = shuttle.fit(vm.dump(),rows[:depth])
                    mismatch = sum((z!=y) for u,q,reply in rows[:depth]
                                   for z,y in zip(shuttle.infer(vm,head,u,q),reply,strict=True))
                    need((label==k)==(mismatch==0),"wrong mechanism alias after cold refit")
                    misses.append(mismatch)
                record[label] = misses
            errors[k] = record
        summary[g] = dict(checks,installation=(mask,w),diagnostic_runs=len(extra)+2,errors=errors)
    counts = dict(rules=len(compiled),presses=sum(x["checked"] for _,x in compiled.values()),
                  runs=32*len(compiled))
    return dict(controls=controls,groups=summary,total=counts)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
