"""Public component checks. Only the two solver arguments enter a fit."""
from collections import Counter
import json
import math
from random import Random

if __package__:
    from . import statistical
else:
    import statistical


def meter(graph,tape,weights):
    temperatures = [[0]*8,[0]*8]
    values = []
    for row in tape:
        a = temperatures[-1]
        after = []
        for i,(p,q,d) in enumerate(graph):
            primary = temperatures[-1-d][p]
            after.append(round((16*row[i]+3*a[i]+2*primary+a[q])/8))
        assert min(after)>=-6 and max(after)<=6
        temperatures.append(after)
        values.append(sum(v*w for v,w in zip(after,weights)))
    return values


def command(rng,size=8):
    return [[rng.choice((-1,0,1)) for _ in range(8)] for _ in range(size)]


def example(k,kind,n,noisy):
    rng = Random('local-thermal-fixtures/replay/'+str(k))
    w = sorted([1,2,3,4]*2)
    rng.shuffle(w)
    delay = rng.sample(range(8),3)
    change = []
    for i in range(8):
        p,q = rng.sample([j for j in range(8) if j!=i],2)
        change.append([p,q,int(i in delay and kind=='delayed')])
    old = [[i,i,0] for i in range(8)]
    truth = change if kind in ('immediate','delayed') else old
    b = rng.randrange(-8,9)
    if kind=='translated':
        b = (b+11)%17-8
    data = []
    for i in range(n):
        tape = command(rng)
        if i==0:
            tape[:-1] = [[0]*8 for _ in range(7)]
        raw = [b]
        for y in meter(truth,tape,w):
            noise = rng.getrandbits(4).bit_count()-2
            raw.append(b+y+(noise if noisy else 0))
        data.append([tape,raw])
    return data,w,truth


def check_graph(graph,rows,w,noisy,record):
    delay = sum(d for p,q,d in graph)
    if graph==[[i,i,0] for i in range(8)]:
        assert record['family']=='old'
    else:
        assert delay in (0,3)
        assert record['family']==('delayed' if delay else 'immediate')
        assert all(0<=p<8 and 0<=q<8 and d in (0,1) and len({i,p,q})==3
                   for i,(p,q,d) in enumerate(graph))
    readings = []
    for tape,raw in rows:
        readings.extend(b-raw[0]-a for a,b in zip(meter(graph,tape,w),raw[1:]))
    assert record['sse']==sum(r*r for r in readings)
    assert record['ones']==sum(abs(r)==1 for r in readings)
    assert record['twos']==sum(abs(r)==2 for r in readings)
    assert record['violations']==sum(abs(r)>(2 if noisy else 0) for r in readings)
    if record['violations']:
        assert record['log_likelihood'] is None
    else:
        expected = sum(math.log((1,4,6,4,1)[r+2]/16) for r in readings) if noisy else 0.
        assert math.isclose(record['log_likelihood'],expected,abs_tol=1e-10)


def run_one(k,kind,n,noisy):
    rows,w,truth = example(k,kind,n,noisy)
    graphs,stats = statistical.bank(rows,w,noisy)
    assert len(graphs)==len(stats['scores']) and stats['scores'][0]==stats['best']
    assert bool(stats['support'])!=bool(stats['fallback'])
    assert stats['frames']==8*n*stats['simulations']
    for g,r in zip(graphs,stats['scores']):
        check_graph(g,rows,w,noisy,r)
    for key,per in stats['by_family'].items():
        neighbors = {'immediate':47396,'delayed':73856,'old':0}[key]
        assert per['profile_simulations']==per['profiles']*neighbors
    scores = Counter(fits=1,truth_selected=int(graphs[0]==truth),
                     truth_retained=int(truth in graphs),fallback=stats['fallback'],
                     multiple=int(stats['support']>1),support=stats['support'],
                     cycles_capped=stats['cycles_capped'],archive_capped=stats['archive_capped'],
                     profile_capped=stats['profile_capped'],proposals=stats['proposals'],
                     simulations=stats['simulations'],frames=stats['frames'])
    test = Random('local-thermal-fixtures/validation/'+str(k))
    for _ in range(128):
        tape = command(test,16)
        target = meter(truth,tape,w)
        predicted = meter(graphs[0],tape,w)
        scores.update(tapes=1,exact_terminal=int(target[-1]==predicted[-1]),
                      exact_trajectory=int(target==predicted),
                      terminal_absolute=abs(target[-1]-predicted[-1]),
                      path_absolute=sum(abs(a-b) for a,b in zip(target,predicted)))
    return scores


def run():
    output = {}
    for noisy,n in ((True,8),(True,16),(True,32),(False,16)):
        for kind in ('immediate','delayed','old','translated'):
            condition = ('error' if noisy else 'clean')+'-'+str(n)+'-'+kind
            counts = Counter()
            for k in range(8 if kind in ('immediate','delayed') else 1):
                counts.update(run_one(k,kind,n,noisy))
            output[condition] = dict(counts)
    return output


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,indent=2))
