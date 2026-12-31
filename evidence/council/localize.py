"""Examiner only. No output from this module is an input to the learner."""
import sys
import numpy as np
from lab.council import build,execute,fit
from .records import measure,archive,read,require,digest
from .host import world
from .interface import program


def tournament(ranks):
    r = np.asarray(ranks)[:,1:]
    return ((r[:,:,None]>r[:,None,:]).sum(0)>len(r)//2).astype(np.int32)


def assess(record,tape,goal,observed):
    g,k = record['g'],record['k']
    post,order,f,m,flip = world(g,k)
    graph = tournament(order)
    truth = np.array(goal['p'])/100.
    actual = (truth>.5)^bool(flip)
    items = record['blocks']['16']['banks']['live']['proposals']
    slots = []
    for s in items:
        a = s[0]=='+'
        r = [[0]+[ord(t)-97 for t in s[j:j+24]] for j in range(1,len(s),24)]
        program(a,r)
        raw = build(a,r).dump()
        v = tournament(r)
        code = execute(raw,tape['x'])
        z = execute(raw,goal['x'])
        scores = []
        for n in (16,32):
            p = fit(code[:n],tape['y'][:n])
            scores.append(float((1-(truth-p[z])**2).mean()))
        slots.append(dict(raw=digest(raw.encode()),wrong=int(np.count_nonzero(graph!=v)//2),
            cycles=int(np.trace(v@v@v)//3),miss=int(np.count_nonzero(z!=actual)),
            mode=a==post,q=scores))
    index = items.index(record['arms']['live']['work']['key'])
    require(slots[index]['raw']==observed['arms']['live']['16']['artifact'],'wrong bytes')
    require(slots[index]['q']==[observed['arms']['live'][n]['q'] for n in ('16','32')],'old scores')
    return dict(slots=slots,selected=index,truth_cycles=int(np.trace(graph@graph@graph)//3))


def audit(tape,row,goal,grades):
    report,cost = measure(assess,row,tape,goal,grades)
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],cost=cost,**report)


if __name__=='__main__':
    b = sys.argv[1]
    parts = [read(s) for s in ['tapes-'+b,'ballots-'+b,'goals','evaluated-'+b]]
    archive('audit-'+b,lambda g,k:audit(*(x[g,k] for x in parts)))
