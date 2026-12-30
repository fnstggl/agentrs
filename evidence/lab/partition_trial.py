"""Matched buyer-by-reader experiment. Existing relay donors, new latch devices."""
from random import Random
from time import process_time_ns
import sys,json
from .latch_trial import words,history,grade,gate,fixed
from .latch import weights,restart,compile_graph,readout
from .partition_buy import buyer

MODES=('ordinary','bank','protect')
GROUPS=('recurring','unrelated','keep','relabel')


def device(k,i,kind):
    rng=Random(f'partition-device/{k}/{i}')
    if kind in ('keep','relabel'):
        return lambda w:(w[-1]&1)^int(kind=='relabel')
    hidden=gate(Random(f'undocumented-{k}/{i%3}/False' if kind=='recurring'
                       else f'partition-independent/{k}/{i}'))
    a,b,c,d=rng.sample(range(4),4)
    root=gate(rng)
    def reply(w):
        s=0
        for x in w:
            u=4*(x>>a&1)+2*(x>>b&1)+(x>>c&1)
            z=(hidden>>u)&1
            s=(root>>(4*z+2*(x>>d&1)+s))&1
        return s
    return reply


def case(k,i,kind,banks):
    start=process_time_ns()
    seed=f'control-732/{k}/{i}'
    host=device(k,i,kind)
    own,other=banks
    priors={n:weights(b) for n,b in zip(('own','uniform','other'),(own,[],other))}
    def block(label,n,m):
        return words(Random(label+seed),n,m)
    def measure(W):
        return [[w,host(w)] for w in W]
    initial=measure(block('initial',8,5))
    anchor=block('anchor',128,8)
    passive=block('fill',8,6)
    receipt={}
    for mode in MODES:
        trial=[]
        def ask(w):
            assert len(trial)<8
            y=host(w)
            trial.append([w,y])
            return y
        events,work=buyer(initial,ask,anchor,seed,own,mode)
        assert [e['word'] for e in events]==[w for w,y in trial]
        data=initial+trial+measure(passive[len(trial):])
        curves={}
        for n in (12,16):
            curves[str(n)]={a:restart(p,data[:n],anchor)[0] for a,p in priors.items()}
        receipt[mode]=dict(work=work,events=events,block=data[8:],curves=curves)
    # At a fixed budget all passive data are available for selection. Use
    # the same cold reader on every policy. We are testing acquisition.
    live=receipt['protect']['curves']['16']['own']
    raw=json.dumps(live)
    data=initial+receipt['protect']['block']
    arms=dict(live=live,restore=json.loads(raw),cut=[240,*live[1:]] if live else None,
              library=fixed(data,own,anchor)[0],cold=restart(priors['own'],data[::-1],anchor)[0])
    late=measure(block('late',16,7))
    data+=late
    new=restart(priors['own'],data,anchor)[0]
    questions=measure(block('score',256,9))
    for arm in receipt.values():
        arm['results']={n:{a:grade(g,(initial+arm['block'])[:int(n)],questions)
                            for a,g in reps.items()} for n,reps in arm['curves'].items()}
        arm['results']['32']={a:grade(g,initial+arm['block']+late,questions)
                              for a,g in arm['curves']['16'].items()}
    programs={str(n):compile_graph(json.loads(raw),readout(live,data[:n])) for n in (16,32)}
    scores={str(n):{a:grade(g,data[:n],questions) for a,g in arms.items()} for n in (16,32)}
    return dict(history=k,i=i,kind=kind,receipt=receipt,data=data,questions=questions,
                late=dict(graph=new,score=grade(new,data,questions)),arms=arms,scores=scores,
                programs=programs,cpu_ns=process_time_ns()-start)


if __name__=='__main__':
    k=int(sys.argv[2])
    banks=history(sys.argv[1],k)
    with open(sys.argv[3],'x') as f:
        for i in range(6):
            for kind in GROUPS:
                print(json.dumps(case(k,i,kind,banks),separators=(',',':')),file=f,flush=True)
