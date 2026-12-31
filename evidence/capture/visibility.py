"""Check known deployments and diagnostic histories on separate development clones."""
from itertools import combinations
import json
from random import Random
import numpy as np
from lab.capture import build,trace
from lab.rollup import predict,check
from work.route import canonical,digest
from .host import witness,goals,port,opening,labels,KINDS


def lots(g,b):
    rng = Random(12474310+100000*b+g)
    def row():
        return [rng.randrange(-3,4) for _ in range(6)]
    if b==0:
        data = [[row() for _ in range(8)] for _ in range(14)]
    else:
        suffix = [[0]*6 for _ in range(7)] if b==1 else [row() for _ in range(7)]
        data = [[row()]+suffix for _ in range(14)]
    return [opening(0),opening(1)]+data


def record(g,k):
    tree,s = witness(g,k)
    vm = build(tree)
    raw = vm.dump()
    q = goals(g)
    z = np.asarray(labels(g,k,q))
    out = s*predict(raw,q)
    check(np.array_equal(out,z) and np.array_equal(z,s*trace(tree,q)))
    check(int((z+1==z).sum())==0)
    result = dict(tree=tree,sign=s,sha=digest(raw.encode()),bytes=len(raw),nodes=len(vm.ops),
                  cells=len(vm.initial),goal=digest(canonical(z.tolist())),
                  all=int(z.size),reverse=int((z==-z).sum()),wrong=0)
    if k not in KINDS[3:]:
        return result
    tests = []
    for j in range(4):
        ask = port(g,k)
        x = lots(g,j)
        y = np.array([ask(log) for log in x])
        z,states,take = trace(tree,x,True)
        check(np.array_equal(s*z,y) and np.array_equal(s*predict(raw,x),y))
        pairs = dict(terminal=[],delayed=[],masked=[])
        if j:
            for a,b in combinations(range(2,16),2):
                check(x[a][1:]==x[b][1:])
                if y[a,-1]!=y[b,-1]:
                    pairs['terminal'].append([a,b])
                diff = np.flatnonzero(y[a]!=y[b])
                if len(diff) and diff[0]>0:
                    t = int(diff[0])
                    pairs['delayed'].append([a,b,t])
                    hidden = [c for c in range(2) if states[a,1,c]!=states[b,1,c] and
                              any(take[i,0,c] and states[i,1,c]<states[i,1,1-c] for i in (a,b))]
                    if hidden:
                        pairs['masked'].append([a,b,t,hidden,states[[a,b],1].tolist(),take[[a,b],0].tolist()])
        tests.append(dict(inputs=digest(canonical(x)),y=y.tolist(),
                          pairs={p:[len(v),v[:1]] for p,v in pairs.items()}))
    result['tests'] = tests
    return result


def group(g):
    data = {k:record(g,k) for k in KINDS}
    a,b = (data[k]['tests'][0]['y'] for k in KINDS[3:])
    check(a[:2]==b[:2])
    diff = [j+1 for j in range(16) if a[j]!=b[j]]
    return dict(g=g,cases=data,first=min(diff,default=None))


if __name__=='__main__':
    print(json.dumps([group(g) for g in range(16)],sort_keys=True,separators=(',',':')))
