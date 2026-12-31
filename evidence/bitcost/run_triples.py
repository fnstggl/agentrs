"""Apply the independent two-measurement solver to its registered scripts."""
from . import triples
from .collect import archive,buy,read,measure
from .fit import save
from lab.bitcost import build
from work.route import require,canonical,digest


def run():
    triples.validate()
    archive('tapes','triples',lambda g,k:buy(g,k,triples.probe))
    data = read('tapes','triples')

    def export(x,y):
        k,v,level,work = triples.fit(x,y)
        require(sorted(v)==[j//6 for j in range(36)],'balance')
        p = build(k,v,level)
        model = dict(kind=k,v=v,level=level,loss=None,ops=len(p.ops),
                     cells=len(p.initial),**save(p.dump()))
        return dict(models=dict(triples=model),bill=work)

    def unit(g,k):
        d = data[g,k]['data']
        out = {}
        for m in (16,32):
            x,y = d['x'][:m],d['y'][:m]
            s = digest(canonical([x,y]))
            z,c = measure(export,x,y)
            require(s==digest(canonical([x,y])),'purchase')
            out[str(m)] = dict(**z,sha=s,cost=c)
        return dict(g=g,k=k,caps=out)
    archive('triples','triples',unit)


if __name__=='__main__':
    run()
