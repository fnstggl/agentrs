"""Privileged feasibility diagnostics only. Separate truth from fresh rate estimates."""
from .collect import read,ROOT,measure
from . import host,design
from lab.changeover import build,execute,refit,predict
from work.route import canonical,commit_once,require,digest
from itertools import permutations
import numpy as np


def score(raw,x,y,words,target):
    v = execute(raw,x+words)
    head = refit(v[:len(y)],y)
    pred = predict(v[len(y):],head)
    err = np.abs(pred-target)
    return dict(head=head.tolist(),hits=int((err<=2.5).sum()),absolute=float(err.sum()),
                counts=digest(v.astype('<i4').tobytes()),pred=pred.tolist())


def witness(spec):
    row = spec['recipe'][0]
    a,b = row.index(1),row.index(0)
    short = [[a,a,b,b]*2,[a]*4+[b]*4]
    long = [[a,a,b,b]*4,[a]*8+[b]*8]
    for x in short:
        host.validate(x,8)
    raw = build('Original',[i%3 for i in range(10)]).dump()
    for pair in (short,long):
        v = execute(raw,pair)
        require((v[0]==v[1]).all(),'starting collision')
    truth = [host.bill(spec,w) for w in long]
    require(abs(truth[0]-truth[1])>=9,'separation')
    return dict(pair=long,costs=truth,probe=short)


def run(name):
    tapes = read('tapes',name)
    out = []
    for (g,k),record in tapes.items():
        data = record['data']
        s = host.world(g,k)
        prog = build(k,s['recipe'])
        raw = prog.dump()
        words = host.goals(g)
        target = [host.bill(s,w) for w in words]
        allwords = data['x']+words
        oracle = execute(raw,allwords)
        require(oracle.tolist()==[host.counts(s,w) for w in allwords],'executor')
        expected = predict(oracle[32:],np.array([s['offset']]+s['rates'])*s['sign'])
        require(np.max(np.abs(expected-target))<1.e-10 and
                (np.abs(-expected-target)>2.5).all(),'exact and wrong')
        caps = {}
        for n in (16,32):
            r = score(raw,data['x'][:n],data['y'][:n],words,target)
            r['rank'] = int(np.linalg.matrix_rank(oracle[:n]))
            caps[str(n)] = r
        info = None
        if k in host.LAWS[3:]:
            info = witness(s)
            masks = design.dictionaries(data['x'],np.array(s['recipe'],np.int8))
            require(np.array_equal(masks[int(k=='Confirm')],oracle[:32]),'support counts')
            if k=='Confirm':
                twin = tapes[g,'Immediate']['data']
                require(data['y'][:2]==twin['y'][:2],'openings')
                a = s['recipe'][0].index(1)
                require(abs(host.bill(s,[a])-host.bill(host.world(g,'Immediate'),[a]))>=1.5,'twin')
        out.append(dict(g=g,k=k,caps=caps,proof=info,raw=digest(raw.encode()),bytes=len(raw),
                        cells=len(prog.initial),nodes=len(prog.ops),goal_sha=digest(canonical(words)),
                        target=target,exact=128,inverted=0))
    return out


if __name__=='__main__':
    import sys
    for b in sys.argv[1:]:
        rows,c = measure(run,b)
        for law in host.LAWS:
            print(b,law,[(sum(r['caps'][n]['hits'] for r in rows if r['k']==law),
                          min(r['caps'][n]['rank'] for r in rows if r['k']==law)) for n in ('16','32')])
        commit_once(ROOT/f'check-{b}.json',canonical(rows)+b'\n')
        print(c)
