"""Independent replay and all-positive-word audit of the paid sparse procedure."""
from collections import Counter, deque
from hashlib import sha256
from random import Random
import json

from lab.graph import Program
from lab.polarity import Limit
from lab.refutation import learn
from splice.review.suffix_check import Certificate, symbolic_check


def require(ok, message):
    if not ok:
        raise ValueError(message)


def public_words():
    r = Random(73210)
    return [tuple(r.randrange(3) for _ in range(r.randint(1,64))) for _ in range(128)]


def sources():
    # Each rotating instrument has its own pointer and bit. In addressed mode
    # include a one-step probe flag on every pair, even when unreachable.
    for n in range(3,17):
        for broadcast in (False, True):
            if broadcast and n not in (3,4,5,6,7,8,12,15,16):
                continue
            fam = []
            for lane in range(n):
                op, out = [], []
                for s in range(4*n):
                    ptr,bit,probe = s//4,s//2%2,s%2
                    out.append(bit if broadcast else bit*probe*(ptr==lane))
                    op.extend([4*((ptr+1)%n)+bit*2, 4*ptr+2*(bit^(ptr==lane)), 4*ptr+bit*2+1])
                fam.append((op,out))
            yield ('broadcast' if broadcast else 'addressed')+str(n), fam
    for n in range(2,9):
        op = []
        for state in range(n):
            op += [(state+1)%n, {0:1,1:0}.get(state,state), min(n-2,state)]
        yield 'reverse'+str(n), [(op,[1]+[0]*(n-1))]
    r = Random(73129)
    for j in range(16):
        n = j%4+2
        fam = [([r.randrange(n) for _ in range(3*n)], [r.randrange(2) for _ in range(n)])
               for _ in range(3)]
        yield 'generic'+str(j), fam


def answer(source,w):
    op,out = source
    s = 0
    for x in w:
        s = op[3*s+x]
    return out[s]


class Meter:
    def __init__(self,sources):
        self.sources = sources
        self.paid = {}
        self.events = 0
    def __call__(self,i,w):
        require(0<=i<len(self.sources) and type(w) is tuple and w and all(0<=v<3 for v in w),"purchase")
        require((w,i) not in self.paid,"repeated fresh call")
        if len(w)>256 or len(self.paid)>=65536 or self.events+len(w)>2**22:
            raise RuntimeError("measurement cap")
        self.events += len(w)
        self.paid[w,i] = y = answer(self.sources[i],w)
        return y


def count_nodes(rows):
    # Count distinct expressions as structural tuples. Include input plus
    # one read and one delayed write per register.
    ops = set()
    def put(*items):
        ops.add(items)
        return items
    def wire(k):
        if k<0:
            return put("integer",-1-k)
        return put("negated",k//2) if k%2 else ("read",k//2)
    for row in rows:
        if all(k<0 for k in row):
            put("lookup",row)
        else:
            default = max(row,key=row.count)
            term = wire(default)
            for x,k in enumerate(row):
                if k!=default:
                    term = put("select",put("if",put("integer",x)),wire(k),term)
    return 1 + 2*(len(rows)-1) + len(ops)


def replay(m,paid,probes):
    """Reconstruct all sparse choices using only the recorded scalar stream.

    Simulate the learned instrument forward on whole columns packed as
    integers. Rebuild each signature modulo sign by its first component.
    """
    bill = Counter()
    mask = (1<<m)-1
    accepted,log,contexts = {},[],[]
    stream = iter(paid.items())
    def get(w,i):
        bill["requests"] += 1
        if (w,i) not in accepted:
            pair,y = next(stream)
            require(pair==(w,i),"out-of-order scalar purchase")
            accepted[pair] = y
        return accepted[w,i]

    def fit(old):
        reps,ports,anchors,cols = {},{},{},{}
        pending = [()]
        def register(q):
            bill["signatures"] += 1
            col = sum(get(q,i)<<i for i in range(m))
            cols[q] = col
            key = col if col%2==0 else col^mask
            if key not in ports:
                if len(ports)==16:
                    raise Limit("slots",bill)
                ports[key] = 2*len(ports) + col%2
                anchors[q] = col
            tag = ports[key]^(col%2)
            # Append one disagreement from the corresponding reset reading
            # for each measured (history, terminal) pair. Globally flipping a
            # column preserves all these disagreement bits.
            delta = sum((get(h+q,i)^(col>>i&1))<<j for j,(h,i) in enumerate(contexts))
            if not delta:
                return -1-tag
            profile = key,delta
            if profile not in reps:
                if len(reps)==32:
                    raise Limit("registers",bill)
                reps[profile] = 2*len(reps) + col%2
                pending.append(q)
            return reps[profile]^(col%2)

        for j,q in enumerate(old):
            require(register(q)==2*j,"lost distinction")
        rows = [tuple(register((x,)+q) for x in range(3)) for q in pending]
        bill["builds"] += 1
        nodes = count_nodes(rows)
        if nodes>256:
            raise Limit("instructions",bill)
        bill["nodes_emitted"] += nodes
        origin = tuple(anchors.values())
        def binding(k):
            if k<0:
                t = -1-k
                return 0,origin[t//2]^(mask*(t%2))
            return 1+k//2,mask*(k%2)
        maps = [tuple(binding(row[x]) for row in rows) for x in range(3)]
        init = tuple(cols[q] for q in pending[1:])
        cache = {(): (0,*init)}
        def state(w):
            if w not in cache:
                prev = state(w[:-1])
                cache[w] = (0,*(prev[j]^b for j,b in maps[w[-1]][1:]))
            return cache[w]
        def predict(w,i):
            j,b = maps[w[-1]][0]
            return (state(w[:-1])[j]^b)>>i&1
        return pending,rows,anchors,init,maps,predict

    old = ()
    offers = deque((w,i) for w in probes for i in range(m))
    while True:
        try:
            pending,rows,anchors,init,maps,predict = fit(old)
        except Limit as e:
            outcome = e.kind
            break
        if log:
            log[-1]["after"] = len(pending)-1
            require(log[-1]["after"]>len(old),"repair made no progress")
        old = tuple(pending[1:])
        for (w,i),y in accepted.items():
            bill["checks"] += 1
            forecast = predict(w,i)
            if forecast!=y:
                break
        else:
            while offers:
                w,i = offers.popleft()
                bill["probe_predictions"] += 1
                forecast = predict(w,i)
                y = get(w,i)
                if forecast!=y:
                    break
            else:
                outcome = old,tuple(rows),anchors,init
                break
        # Derive one word and sign for each interior point of the
        # old machine's single source path. Prediction is the far endpoint.
        links = [(w,0,len(w))]
        pos,selector,orientation = len(w),0,0
        while pos:
            pos -= 1
            selector,b = maps[w[pos]][selector]
            orientation ^= b>>i&1
            if not selector:
                require(orientation==forecast,"literal endpoint")
                links.append(None)
                break
            links.append((w[:pos]+pending[selector],orientation,pos))
            if pos==0:
                require((init[selector-1]>>i&1)^orientation==forecast,"reset endpoint")
        lo,hi = 0,len(links)-1
        while hi-lo>1:
            cut = (lo+hi)//2
            word,polarity,_ = links[cut]
            if get(word,i)^polarity==y:
                lo = cut
            else:
                hi = cut
            bill["bisections"] += 1
        word,polarity,k = links[lo]
        h,q = w[:k-1],word[k-1:]
        require(h and (h,i) not in contexts and accepted[h+q,i]^polarity==y,"new context")
        # Check an actual conflicting observation of the previously
        # inferred literal or alias, including its local sign.
        previous_row = pending.index(q[1:])
        src,b = maps[q[0]][previous_row]
        expected = (accepted[h+pending[src],i] if src else 0)^(b>>i&1)
        require(expected!=accepted[h+q,i],"not a refutation")
        contexts.append((h,i))
        bill["discriminators"] += 1
        log.append(dict(w=w,i=i,actual=y,predicted=forecast,prior=len(old),
                        history=h,refuted=q))
    require(accepted==paid,"extraneous purchases")
    return outcome,bill,log


def certify(model,fam):
    """Exact per-terminal reachability on (source state, wire, bit) triples.

    -1 is an always-zero wire supplying literals. A projection onto single
    wires is lossless because an event reads at most one old wire per output.
    """
    graph = model.graph
    vm = Program.load(graph.program().dump())
    symbolic_check(graph,vm)
    seen = 0
    for i,(op,out) in enumerate(fam):
        def decode(tag):
            return model.values[tag//2][i]^(tag&1)
        arcs = {}
        for target,row in enumerate((graph.emission,*graph.update),start=-1):
            for x,k in enumerate(row):
                wire,sign = (-1,decode(-1-k)) if k<0 else (k//2,k%2)
                arcs.setdefault(wire,[]).append((x,target,sign))
        frontier = [(0,-1,0)]
        frontier.extend((0,j,decode(tag)) for j,tag in enumerate(vm.initial))
        path = dict.fromkeys(frontier,())
        for state,wire,bit in frontier:
            seen += 1
            prefix = path[state,wire,bit]
            if wire<0:
                for x in range(3):
                    item = (op[3*state+x],-1,0)
                    if item not in path:
                        path[item] = prefix+(x,)
                        frontier.append(item)
            for x,target,sign in arcs.get(wire,()):
                nxt = op[3*state+x]
                b = bit^sign
                if target<0:
                    if b!=out[nxt]:
                        w = prefix+(x,)
                        require(decode(vm.run(w)[-1])==b!=answer(fam[i],w),"invalid witness")
                        return dict(i=i,w=w,predicted=b,actual=out[nxt]),seen
                else:
                    item = nxt,target,b
                    if item not in path:
                        path[item] = prefix+(x,)
                        frontier.append(item)
    return None,seen


def verify_record(row,meter,bill,log,stop=None,model=None,witness=None):
    def canonical(item):
        return json.dumps(item,separators=(",",":"),sort_keys=True).encode()
    n = len(meter.paid)
    transcript = b"".join(bytes([i,*w,3,y]) for (w,i),y in meter.paid.items())
    summary = dict(events=meter.events,requested=n,resets=n,responses=n)
    result = dict(bill=summary,internal=bill,repairs=len(log),exact=False,
                  edits=sha256(canonical(log)).hexdigest(),transcript=sha256(transcript).hexdigest())
    if log:
        result["initial_edit"] = log[0]
    if stop:
        result["stop"] = stop
    else:
        vm = model.graph.program()
        raw = vm.dump().encode()
        summary["requested"] += len(model.anchors)*len(meter.sources)
        first = None
        if witness:
            require(witness["i"]==len(meter.sources)-1,"unchecked later terminals")
            first = dict(actual=witness["actual"],predicted=witness["predicted"],
                         terminal=witness["i"],word=witness["w"],purchased=False)
        result.update(first=first,wrong_terminals=int(bool(first)),exact=first is None,
                      bytes=len(raw),program=sha256(raw).hexdigest(),slots=model.graph.slots,
                      nodes=len(vm.ops),cells=len(vm.initial),
                      anchors=sha256(b"".join(model.values)).hexdigest())
    require(canonical(row)==canonical(result),"archived measurement mismatch")


def audit(fam,probes,twin=None,record=None):
    meter = Meter(fam)
    bill,log = Counter(),[]
    try:
        model = learn(3,len(fam),meter,probes,"sparse",bill,log)
    except Limit as e:
        outcome = e.kind
    else:
        outcome = "returned"
    rec,reconstructed,logged = replay(len(fam),meter.paid,probes)
    require(reconstructed==bill and log==logged,"account or log differs")
    compact = dict(calls=len(meter.paid),events=meter.events,repairs=sum("after" in e for e in log))
    if outcome!="returned":
        require(rec==outcome,"wrong stop")
        if record is not None:
            verify_record(record,meter,bill,log,stop=outcome)
        return dict(compact,outcome=outcome)
    tests,rows,anchors,init = rec
    cols = tuple(sum(b<<i for i,b in enumerate(col)) for col in model.values)
    def decode(tag):
        return cols[tag//2]^((tag&1)*((1<<len(fam))-1))
    g = model.graph
    require(tests==model.tests and rows==(g.emission,*g.update),"rules differ")
    require(tuple(anchors)==model.anchors and tuple(anchors.values())==cols,"unpaid calibration")
    require(tuple(map(decode,g.initial))==init,"initialization")
    # Every representative can be read with no sign by its own suffix.
    # Check each tail step, which inductively establishes the whole path.
    for j,q in enumerate(tests):
        tail = 1+tests.index(q[1:]) if q[1:] else 0
        require(rows[tail][q[0]]==2*j,"missing test path")
    witness,count = certify(model,fam)
    if witness:
        require((witness["w"],witness["i"]) not in meter.paid,"missed a purchase")
        compact.update(witness=witness)
        require(len(witness["w"])<=len(fam[witness["i"]][1])+max(map(len,tests),default=0),
                "longer than a shortest refutation")
    if record is not None:
        verify_record(record,meter,bill,log,model=model,witness=witness)
    if twin:
        require(witness and witness["i"]==2 and witness["w"]==(2,0,2),"generic witness")
        require(answer(twin[2],witness["w"])==witness["predicted"],"same reply")
        other,charges,logs = Meter(twin),Counter(),[]
        fit = learn(3,len(twin),other,probes,"sparse",charges,logs)
        require(list(meter.paid.items())==list(other.paid.items()),"different transcript")
        require(fit==model and charges==bill and logs==log,"different acquisition")
        cert = Certificate(3,fam)
        compact.update(twin_calls=len(other.paid),needed=len(cert.tests),need_slots=len(cert.words))
    return dict(compact,outcome="wrong" if witness else "exact",
                registers=len(tests),slots=g.slots,triples=count)


def challenge():
    # Only (0,0) is accepted, any extension goes to a rejecting sink.
    return [([1,3,3,2,3,3,3,3,3,3,3,3],[0,0,1,0])]


def run():
    probes = public_words()
    rows = {}
    with open("splice/paid.json",encoding="utf8") as handle:
        ledger = json.load(handle)
    for name,fam in sources():
        # Post hoc ambiguity witness with the same named graph prior.
        twin = None
        if name=="generic10":
            twin = fam[:2]+[([1,0,3,1,1,1,3,0,3,2,3,1],[1,1,0,0])]
        rows[name] = audit(fam,probes,twin,ledger[name]["sparse"])
    require(ledger.keys()==rows.keys(),"unmatched source coverage")
    summary = Counter(row["outcome"] for row in rows.values())
    summary.update({k:sum(row[k] for row in rows.values()) for k in ("calls","events","repairs")})
    trap = audit(challenge(),probes)
    require(trap["outcome"]=="wrong" and trap["witness"]["w"]==(0,0),"missing witness")
    return dict(rows=rows,summary=summary,trap=trap)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
