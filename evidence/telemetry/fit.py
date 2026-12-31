"""Induction on exactly the paid prefixes, including real cold competition."""
import sys
import numpy as np
from lab.telemetry import build, LEVELS
from .interface import history, PAIRS
from .records import archive, canonical, digest, measure, read, require


def single(x,y):
    """Exhaustive always-update one-pair search under the common head prior."""
    a = np.asarray(x,np.int32)
    d = a ^ np.pad(a[:,:-1],((0,0),(1,0)))
    masks = np.asarray(PAIRS,np.int32)[:,None]
    z = ((d.ravel()&masks)==masks).astype(np.int32)
    b = np.ravel(y)
    # Count four (feature, outcome) cells. One row per pair.
    h = np.stack([((z==v)&(b==w)).sum(axis=1) for v in range(2) for w in range(2)],1)
    ll = h@np.log(np.stack([1-LEVELS[:,0],LEVELS[:,0],1-LEVELS[:,1],LEVELS[:,1]]))
    score = np.logaddexp.reduce(ll,axis=1)
    index = int(np.argmax(score))
    return (False,[PAIRS[index]]),dict(pairs=len(PAIRS),heads=ll.size,
                                        best=float(score[index]),tied=int((score==score[index]).sum()))


def export(fn):
    def go():
        (posted,edges),work = fn()
        raw = build(posted,edges).dump()
        return dict(posted=posted,edges=edges,raw=raw,work=work)
    item,cost = measure(go)
    return dict(item,cost=cost)


def prefix(tape,n):
    x,y = tape['x'],tape['y']
    history(x,y,32)
    require(tape['sha']==digest(canonical([x,y])),'ordered tape')
    return x[:n],y[:n]


def base(tape):
    from .host import world
    g,k = tape['g'],tape['k']
    a = {'start':export(lambda:((False,[3]),{})),
         'oracle':export(lambda:(world(g,k)[:2],dict(privileged=True)))}
    for n,name in [(16,'single'),(32,'single-cold')]:
        x,y = prefix(tape,n)
        a[name] = export(lambda:single(x,y))
    return dict(g=g,k=k,sha=tape['sha'],arms=a)


def rival(tape):
    from .rival import solve_report, map_report
    a = {}
    for n,tag in [(16,''),(32,'-cold')]:
        x,y = prefix(tape,n)
        for name,solver in [('projected',solve_report),('map',map_report)]:
            a[name+tag] = export(lambda:solver(x,y))
        require(list(a['projected'+tag]['work']['map'])==
                [a['map'+tag]['posted'],a['map'+tag]['edges']],'MAP consistency')
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],arms=a)


if __name__=='__main__':
    stage,buyer = sys.argv[1:3]
    tapes = read('tapes-'+buyer)
    fn = {'base':base,'fit':rival}[stage]
    archive(stage+'-'+buyer,lambda g,k:fn(tapes[g,k]),int(sys.argv[3]) if len(sys.argv)>3 else 0)
