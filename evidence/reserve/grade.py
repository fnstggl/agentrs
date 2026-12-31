"""Replay a sealed program and recalibrate its binary output on the paid positions."""
import sys
import numpy as np
from lab.reservation import execute,fit
from .port import history,prices
from .records import archive,measure,digest,canonical,read,eligible,require


def code(z):
    return digest(z.astype(np.uint8).tobytes())


def assess(raw,x,y,goal,ok):
    train = execute(raw,x)
    head = fit(train,y)
    z = execute(raw,goal['x'])
    truth = np.asarray(goal['y'])
    require(z.shape==truth.shape==(128,24),'orders')
    correct = head[z]==truth
    metrics = [float(a.mean()) if ok else 0. for a in (correct,correct[:64],correct[64:],~correct)]
    # A diagnostic free head can see the goals. It never grades the live program.
    counts = np.bincount(2*z.ravel()+truth.ravel(),minlength=4).reshape(2,2)
    return dict(head=head.tolist(),q=metrics[0],full=metrics[1],subset=metrics[2],inverse=metrics[3],
                confusion=counts.tolist(),unavoidable=int(counts.min(1).sum()),
                train=code(train),goal=code(z),prediction=code(head[z]),ok=ok,
                train_wrong=int((head[train]!=np.asarray(y)).sum()),artifact=digest(raw.encode()))


def grade(tape,fit_record,goal):
    x,y = tape['x'],tape['y']
    g,k = tape['g'],tape['k']
    require(all((r['g'],r['k'])==(g,k) for r in (fit_record,goal)),'panel')
    history(x,y,32)
    require(tape['sha']==fit_record['sha']==digest(canonical([x,y])),'ordered evidence')
    require(tape['prices']=={str(n):prices(n) for n in (16,32)},'budget')
    arms = {}
    for name,data in fit_record['arms'].items():
        row = {}
        ok = eligible(data['cost']) and eligible(tape['cost'],10)
        for n in ([32] if name.endswith('-cold') else [16,32]):
            result,fee = measure(assess,data['raw'],x[:n],y[:n],goal,ok)
            row[str(n)] = dict(result,cost=fee)
        arms[name] = row
    return dict(g=g,k=k,sha=tape['sha'],arms=arms)


if __name__=='__main__':
    buyer,stage,out = sys.argv[1:4]
    inputs = [read(t) for t in ('tapes-'+buyer,stage+'-'+buyer,'goals')]
    archive(out+'-'+buyer,lambda g,k:grade(*(d[g,k] for d in inputs)))
