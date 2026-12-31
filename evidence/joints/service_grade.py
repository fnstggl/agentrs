"""Post-service quality check. Charge application separately from answering."""
import numpy as np
from lab.joints import execute,fit
from .records import read,require,measure,archive,digest,canonical


def evaluate(output,x,y,goals,truth):
    raw = output['raw']
    require(digest(raw.encode())==output['hash'],'application')
    require(output['prefix']==digest(canonical([x,y])),'prefix')
    head = fit(execute(raw,x),y)
    require(head.tolist()==output['head'],'fresh refit')
    z = execute(raw,goals)
    losses = np.square(head[z]-truth)
    return dict(hash=output['hash'],z=z.tolist(),q=1-float(losses.mean()),
                long=1-float(losses[128:].mean()))


def row(t,r,g):
    tests = {}
    require(r['sha']==t['sha'],'history')
    for schedule,methods in r['tests'].items():
        ratings = {}
        for name,service in methods.items():
            scores = {}
            for stage,record in service['decisions'].items():
                n = int(stage)
                result,cost = measure(evaluate,record,t['data']['x'][:n],t['data']['y'][:n],
                                      g['x'],np.array(g['truth'])/20)
                if not service['within']:
                    result.update(q=0.,long=0.)
                scores[stage] = dict(result,cost=cost,within=service['within'])
            ratings[name] = scores
        tests[schedule] = ratings
    return dict(g=r['g'],k=r['k'],sha=r['sha'],tests=tests)


if __name__=='__main__':
    t,r,g = [read(s) for s in ('tapes-seeker','service','goals')]
    archive('service-grade',lambda j,k:row(t[j,k],r[j,k],g[j,k]))
