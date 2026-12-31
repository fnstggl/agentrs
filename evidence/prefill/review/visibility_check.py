"""Reconstruct commissioning and memory witnesses from the public form specification."""
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

if __package__:
    from . import fields as f
else:
    import fields as f

SOURCES = ('prefill/visibility.py','prefill/visibility.md','prefill/plan.md','prefill/host.py',
           'lab/prefill.py','lab/infix.py','infix/screen.py','infix/host.py','bookflow/compile.py',
           'lab/graph.py','lab/integer_batch.py')


def count():
    # Count onto write assignments by adding the next writer either to an existing
    # nonempty block or to a new singleton block with a yet unnamed address.
    partitions = [1]+[0]*7
    for _ in range(21):
        partitions = [0]+[j*partitions[j]+partitions[j-1] for j in range(1,8)]
    labelings, readers = 1,1
    for j in range(1,8):
        labelings *= j
        readers *= comb(3*j,3)
    cases = 2*partitions[7]*readers
    capacity, bound = 1,2
    while capacity<cases:
        capacity *= 7
        bound += 1
    return dict(writers=partitions[7]*labelings, readers=readers, functions=cases//2,
                minimum=bound, ceiling32=7**30/cases)


def probes(spec):
    if spec[0]=='flat':
        same,other = 0,1
    else:
        group = f.layout(spec)[0]
        same,other = min(group),min(set(range(21))-set(group))
    questions = [([0],same),([2],same),([2,2],same),([2],other),([2,0],same)]
    return f.START+[[0]+[7+v for v in values]+[f.diagnostic(key),154+key]
                    for values,key in questions]


def histories(kind, words, a, flat):
    if kind not in ('last','total'):
        return
    f.check(a[2][-2]==a[3][-2] and a[2][-1]!=a[3][-1], 'hidden history')
    f.check(flat[2][-1]==flat[3][-1], 'installed collision')
    for j,value in enumerate((0,2,2 if kind=='last' else 4,0,0 if kind=='last' else 2),2):
        key = words[j][-1]-154
        want = f.arithmetic(key%7, f.diagnostic(key), value)
        f.check(a[j][-1]==want, 'write, repeat, unlinked read or zero overwrite')


def case(g, name, spec, sign, future, actual):
    from prefill import host

    words = probes(spec)
    allwords = words+future
    f.check(host.reference(g,name)==(spec,sign), 'source draw')
    reference, info, charge = f.replay(spec,allwords)
    if spec==f.INSTALLED:
        installed = reference
    else:
        installed,_,_ = f.replay(f.INSTALLED,allwords)
    histories(name,words,reference,installed)
    values = f.final(reference,sign)
    ys = values[:7]
    want = values[7:]
    # Reopen the public port only as a comparison after reconstructing expected values.
    ask = host.port(g,name)
    f.check([ask(w[:]) for w in words]==ys and host.answers(g,name,future)==want,
            'host replies')
    f.check(len(words)==7 and len(words)<=16<=32, 'witness length')
    correct, paid = f.orient(f.final(reference[:7]),ys)
    head, loss = f.orient(f.final(installed[:7]),ys)
    f.check(correct==sign and min(paid)==0 and max(paid)>0, 'reference orientation')
    f.check((min(loss)>0)==(name in ('last','total','route')), 'installed conflict')
    decoded = [6-v if ys[0]==5 else v for v in ys]
    inferred = [f.arithmetic(i,1,5) for i in range(7)].index(decoded[1])
    f.check((ys[0]==5)==sign and spec[1]==inferred and (name=='route')==(inferred!=0),
            'control identification')
    hits = sum(a==b for a,b in zip(f.final(installed[7:],head),want))
    wrong = sum((v+1)%7==v for v in want)
    expected = dict(**info, tape=f.tape(words,ys), goals=f.sha(want), paid=paid,
                    installed=loss, head=head, hits=hits, wrong=wrong)
    f.check(f.wire(expected)==f.wire(actual), f'{g}-{name} record')
    return charge,expected,f.sha(reference),f.sha(installed)


def run(root, archive):
    from prefill import host
    manifest = {s:f.sha((Path(root)/s).read_bytes()) for s in SOURCES}
    records = json.loads(Path(archive).read_bytes())
    f.check(records['key']==manifest and set(records)=={'key',*(f'{g}.json' for g in range(16))},
            'source manifest or group keys')
    totals = {k:Counter() for k in ('witness','fresh')}
    losses,hits,locks = Counter(),Counter(),[]
    maxima = Counter()
    for g in range(16):
        rows,timing = records[f'{g}.json']
        f.check(set(rows)==set(f.NAMES), 'case keys')
        future = f.fresh(g)
        f.check(host.goals(g)==future and len(future)==128 and
                Counter(map(len,future))==Counter({8:32,10:32,12:32,13:32}), 'future generator')
        pair = []
        for name,(spec,sign) in f.source(g).items():
            charge,expected,traces,flat = case(g,name,spec,sign,future,rows[name])
            for category,words in [('witness',expected['tape']['x']), ('fresh',future)]:
                totals[category].update(f.billing(words))
            for key in ('cells','nodes','size'):
                maxima[key] = max(maxima[key],expected[key])
            maxima['graph_charge'] = max(maxima['graph_charge'], charge)
            losses[name] += min(expected['installed'])
            hits[name] += expected['hits']
            locks.append([g,name,f.sha(expected),f.sha(future),traces,flat])
            if name in ('last','total'):
                pair.append(expected['tape'])
        a,b = pair
        f.check(a['x']==b['x'] and [i for i in range(7) if a['y'][i]!=b['y'][i]]==[4,6],
                'paired differences')
    return dict(cases=len(locks), digest=f.sha(locks), original_bounds=maxima,
                per_witness=f.billing(probes(f.INSTALLED)), totals=totals, exact=count(),
                installed_hits=hits, installed_paid_absolute_error=losses)


if __name__=='__main__':
    print(json.dumps(run(Path.cwd(),sys.argv[1] if len(sys.argv)>1 else 'prefill/visibility.json'),
                     indent=2,sort_keys=True))
