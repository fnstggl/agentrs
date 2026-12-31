"""Select one calibrated predicate network per solver. Cold selection never reads a grade."""
import json
import sys
from lab.joints import build
from . import interface
from .records import (BUYERS, archive, canonical, digest, eligible, measure, require,
                      setup, receipt, read, path, CACHE, commit_once)
from .infer import Grid


def oracle(env):
    k,gear,block = env[:3]
    masks = [15]*5
    if k=='Mesh':
        masks = [9 if v==0 else 6 for v in gear]
    elif k=='Stop':
        masks = [15 ^ (1<<j) for j in block]
    return k=='Rewire',masks,dict(privileged=True)


def emit(answer):
    shift,masks,info = answer
    p = build(shift,masks)
    raw = p.dump()
    return dict(shift=shift,masks=masks,raw=raw,hash=digest(raw.encode()),
                nodes=len(p.ops),cells=len(p.initial),bytes=len(raw.encode()),info=info)


def init():
    from . import challenge
    grid = Grid()
    return (grid,challenge),dict(grid=grid.stats(),challenge=challenge.setup())


def select(solvers,x,y,arm,env=None):
    if arm=='oracle':
        return emit(oracle(env))
    if arm=='start':
        return emit((False,[15]*5,dict(fixed=True)))
    grid,challenge = solvers
    if arm=='challenge':
        return emit(challenge.fit(x,y))
    return emit(grid.fit(x,y,arm))


def row(t,solvers,tag):
    g,k = t['g'],t['k']
    full = t['data']
    require(digest(canonical([full['x'],full['y']]))==t['sha'],'tape hash')
    arms = {}
    for arm in ('start','map','project','challenge','oracle'):
        trials = {}
        for n in (16,32):
            x,y = full['x'][:n],full['y'][:n]
            interface.history(x,y,n)
            env = None
            if arm=='oracle':
                from .host import world
                env = world(g,k)
            # Restartable per cold decision. No previous graph, head or local state.
            p = CACHE/tag/'fit'/f'{g}-{k}-{arm}-{n}.json'
            if not p.exists():
                p.parent.mkdir(exist_ok=True,parents=True)
                rec,cost = measure(select,solvers,x,y,arm,env)
                rec.update(cost=cost,within=eligible(cost),prefix=digest(canonical([x,y])))
                commit_once(p,canonical(rec))
            trials[str(n)] = json.loads(p.read_bytes())
            require(trials[str(n)]['prefix']==digest(canonical([x,y])),'fit hash')
        arms[arm] = trials
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


def main(b,stop=0):
    require(b in BUYERS,'buyer')
    tag = 'fit-'+b
    if path(tag).exists():
        read(tag)
        return
    tapes = read('tapes-'+b)
    solvers = setup(tag,init)
    archive(tag,lambda g,k:row(tapes[g,k],solvers,tag),stop)
    if path(tag).exists():
        receipt(tag)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
