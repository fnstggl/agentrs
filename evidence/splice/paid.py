"""Bounded port and recording. No host parameters enter induction."""
from collections import Counter
from hashlib import sha256
from random import Random
from lab.graph import Program,check
from lab.polarity import Limit,compile_relation
from lab.continuations import exact,Circuit
from lab.refutation import learn
from work.route import canonical
from .wordproof import evaluate,anchors
from .compact import reverse,rotating


def fixtures():
    for n in range(3,17):
        yield 'addressed'+str(n),rotating(n)
        if n<=8 or n in (12,15,16):
            yield 'broadcast'+str(n),rotating(n,True)
    for n in range(2,9):
        yield 'reverse'+str(n),reverse(n)
    rng=Random(73129)
    for j in range(16):
        n=2+j%4
        yield 'generic'+str(j),[([rng.randrange(n) for _ in range(3*n)],
                               [rng.randrange(2) for _ in range(n)]) for _ in range(3)]


def offers():
    rng=Random(73210)
    return tuple(tuple(rng.randrange(3) for _ in range(rng.randint(1,64))) for _ in range(128))


class Port:
    def __init__(self,family):
        self.family=family
        self.memo={}
        self.bill=Counter()
        self.audit=sha256()

    def buy(self,i,w):
        p=self.bill
        check(type(i) is int and 0<=i<len(self.family))
        check(type(w) is tuple and len(w)>0 and all(type(x) is int and 0<=x<3 for x in w))
        p['requested']+=1
        if len(w)>256:
            raise Limit('length',p)
        key=w,i
        if key not in self.memo:
            if p['events']+len(w)>2**22 or len(self.memo)>=65536:
                raise Limit('events' if p['events']+len(w)>2**22 else 'responses',p)
            t,y=self.family[i]
            j=0
            for x in w:
                j=t[3*j+x]
            p['events']+=len(w)
            p['responses']+=1
            p['resets']+=1
            self.memo[key]=y[j]
            self.audit.update(bytes([i,*w,3,y[j]]))
        return self.memo[key]

    def column(self,w):
        return bytes(self.buy(j,w) for j in range(len(self.family)))


def deploy(mode,m,buy,column,probes,bill,log):
    if mode.startswith('forward'):
        from .forward import fit_model,fit_scalar_model
        fitted=(fit_scalar_model(3,m,buy,probes) if 'scalar' in mode
                else fit_model(3,column,probes))
        bill['forward_states']=sum(len(y) for t,y in fitted)
        if mode.endswith('flat'):
            g,stats=compile_relation(3,fitted,state_cap=256)
            q=()
        else:
            g,q,stats=exact(3,fitted)
        bill['composition']=stats
        reps=anchors(g,q)
    else:
        result=learn(3,m,buy,probes,mode,bill,log)
        g=result.graph
        reps=result.anchors
    # This is still paid acquisition, including calibration when a forward
    # compiler selected an anchor that the induction did not previously see.
    values=tuple(column(w) for w in reps)
    if isinstance(g,Circuit):
        vm=g.program()
    else:
        vm=Program.load(g.dump())
    return g,Program.load(vm.dump()),values


MODES=('sparse','vector','prefix','fixed8','fixed32','fixed96',
       'forward-scalar','forward-scalar-flat','forward-vector','forward-vector-flat')


def run_one(family,mode,probes):
    p=Port(family)
    log=[]
    bill=Counter()
    r=dict(bill=p.bill,internal=bill)
    try:
        g,vm,values=deploy(mode,len(family),p.buy,p.column,probes,bill,log)
    except Limit as e:
        r.update(stop=e.kind,exact=False)
        if e.seen!=bill and e.seen!=p.bill:
            r.update(at_limit=e.seen)
    else:
        raw=vm.dump().encode()
        r.update(slots=g.slots,cells=len(vm.initial),nodes=len(vm.ops),
                 bytes=len(raw),program=sha256(raw).hexdigest(),
                 anchors=sha256(b''.join(values)).hexdigest())
        r.update(evaluate(g,vm,values,family))
        if r['first']:
            w=tuple(r['first']['word'])
            r['first']['purchased']=(w,r['first']['terminal']) in p.memo
        if mode in ('sparse','prefix','vector'):
            check(r['exact'] or not r['first']['purchased'])
    r.update(transcript=p.audit.hexdigest(),repairs=len(log),
             edits=sha256(canonical(log)).hexdigest())
    if log:
        r.update(initial_edit=log[0])
    return r


def capacity(family):
    limits={}
    for k,method in [('predictive',lambda:exact(3,family)),
                     ('flat',lambda:compile_relation(3,family,state_cap=256))]:
        try:
            limits[k]=method()[-1]
        except Limit as e:
            limits[k]=dict(e.seen,stop=e.kind)
    return limits


if __name__=='__main__':
    import argparse,json,resource,time
    from pathlib import Path
    from work.route import commit_once
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('--stop',type=int)
    o=parser.parse_args()
    out=o.destination
    out.mkdir(parents=True,exist_ok=True)
    # A change of implementation or probe tape requires a new directory.
    signature=[sha256(Path(p).read_bytes()).hexdigest() for p in
               ['splice/'+p+'.py' for p in ('paid','compact','wordproof','forward','review/polarity_check',
                                            'review/suffix_check','review/suffix_controls')]+
               ['lab/'+p+'.py' for p in ('polarity','graph','continuations','refutation')]+
               ['bookflow/compile.py','splice/measurement.md']]
    queries=offers()
    commit_once(out/'key',canonical([signature,queries]))
    count=0
    for name,family in fixtures():
        for mode in ('capacity',*MODES):
            path=out/(name+'-'+mode+'.json')
            if not path.exists():
                start=time.process_time()
                wall=time.monotonic()
                row=(capacity(family) if mode=='capacity' else run_one(family,mode,queries))
                cost=dict(cpu=time.process_time()-start,wall=time.monotonic()-wall,
                          peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                commit_once(path,canonical([row,cost]))
                count+=1
                if o.stop is not None and count>=o.stop:
                    raise SystemExit
    print(canonical({k:{mode:json.loads((out/(k+'-'+mode+'.json')).read_bytes())[0]
                           for mode in ('capacity',*MODES)} for k,_ in fixtures()}).decode())
