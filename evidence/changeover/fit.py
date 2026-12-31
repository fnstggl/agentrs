"""Record actual executable choices before judging them."""
import sys
from .collect import archive,read,measure
from .solve import solve,export
from work.route import require,canonical,digest


def select(arm,x,y):
    if arm=='search':
        return solve(x,y)
    if arm=='tree':
        from .active import fit
    elif arm=='hub':
        from .hub import fit
    else:
        raise ValueError('solver')
    (kind,recipe),bill = fit(x,y)
    return export({arm:[kind,recipe,None]},bill)


def run(arm,buyer,limit=0):
    tapes = read('tapes',buyer)
    def unit(g,k):
        d = tapes[g,k]['data']
        caps = {}
        for n in (16,32):
            x,y = d['x'][:n],d['y'][:n]
            sha = digest(canonical([x,y]))
            choices,c = measure(select,arm,x,y)
            require(sha==digest(canonical([x,y])),'mutated evidence')
            caps[str(n)] = dict(sha=sha,cost=c,**choices)
        return dict(g=g,k=k,caps=caps)
    archive(arm,buyer,unit,limit)


if __name__=='__main__':
    run(*sys.argv[1:3],int(sys.argv[3]) if len(sys.argv)>3 else 0)
