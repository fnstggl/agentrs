"""Fresh fit in a separate process. Only the serialized program may predict."""
import sys
import numpy as np
from lab.telemetry import execute, fit
from .records import archive, measure, read, digest, require, eligible, canonical
from .interface import history, prices


def code(x):
    return digest(np.asarray(x,dtype=np.uint8).tobytes())


def scores(raw, x, y, goal, ok):
    train = execute(raw,x)
    head = fit(train,y)
    z = execute(raw,goal['x'])
    truth = np.asarray(goal['p'])/100
    prediction = head[z]
    reward = 1-(truth-prediction)**2
    return dict(head=head.tolist(),q=float(reward.mean()) if ok else 0.,
                walk=float(reward[:64].mean()) if ok else 0.,
                sparse=float(reward[64:].mean()) if ok else 0.,
                inverse=float(1-((truth-(1-prediction))**2).mean()) if ok else 0.,
                train=code(train),goal=code(z),artifact=digest(raw.encode()),ok=ok)


def grade(tape,row,goal):
    g,k = tape['g'],tape['k']
    x,y = tape['x'],tape['y']
    history(x,y,32)
    require(tape['prices']=={str(n):prices(n) for n in (16,32)},'bill')
    require(tape['sha']==row['sha']==digest(canonical([x,y])),'prefix')
    require(all((t['g'],t['k'])==(g,k) for t in (row,goal)),'matching records')
    a = {}
    for name,data in row['arms'].items():
        ok = eligible(tape['cost'],10) and eligible(data['cost'])
        line = {}
        for n in ([32] if name.endswith('-cold') else [16,32]):
            item,cost = measure(scores,data['raw'],x[:n],y[:n],goal,ok)
            line[str(n)] = dict(item,cost=cost)
        a[name] = line
    return dict(g=g,k=k,sha=row['sha'],arms=a)


def grade_all(buyer,stage,out,stop=0):
    tape,rows,goals = (read(s) for s in ['tapes-'+buyer,stage+'-'+buyer,'goals'])
    archive(out+'-'+buyer,lambda g,k:grade(tape[g,k],rows[g,k],goals[g,k]),stop)


if __name__=='__main__':
    buyer,stage,out = sys.argv[1:4]
    grade_all(buyer,stage,out,int(sys.argv[4]) if len(sys.argv)>4 else 0)
