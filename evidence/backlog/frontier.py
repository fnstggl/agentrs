"""Post-release coverage only. No import from this module on the decision path."""
import sys
import numpy as np
from . import learned,grade,host
from .compile import emit
from .records import require,digest,read,measure,archive


def evaluate(bank,n,t,goal):
    x,y,z=goal
    rows=[]
    for j,row in enumerate(bank):
        r=emit(learned.spec(row,j))
        f=grade.predict(r['raw'],x,y)
        feature=digest(f.astype('i1').tobytes())
        grades={}
        for m in ((16,32) if n==16 else (32,)):
            h=grade.refit(r['raw'],t['x'][:m],t['y'][:m])
            grades[m]=[h,int(np.abs(h*f-z).sum()),feature]
        rows.append(dict(sha=r['sha'],grades=grades))
    return rows


def scan(t,r):
    g,k=t['g'],t['k']
    require((r['g'],r['k'],r['sha'])==(g,k,t['sha']),'tape')
    goal=host.goals(g,k)
    results={}
    for n,tag in [(16,'live'),(32,'live-cold')]:
        bank=np.array(r['banks'][str(n)])
        require(digest(bank.tobytes())==r['arms'][tag]['work']['bank'],'bank')
        results[n]=evaluate(bank,n,t,goal)
    return results


def unit(t,r):
    z,c=measure(scan,t,r)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],rows=z,cost=c)


if __name__=='__main__':
    for name in sys.argv[1:]:
        tapes=read('buy-'+name)
        fitted=read('learned-'+name)
        archive('frontier-'+name,lambda g,k:unit(tapes[g,k],fitted[g,k]))
