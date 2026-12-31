"""Replay frozen measurements as inputs, with no calls to the simulator."""
import sys
from .collect import read,measure,archive
from .active import probe
from .fit import select
from work.route import require,canonical,digest


def run(stage,buyer):
    tapes = read('tapes',buyer)
    fits = None if stage=='purchase' else read(stage,buyer)
    def check(g,k):
        record = tapes[g,k]['data']
        if stage=='purchase':
            require(buyer=='active','active only')
            seen = []
            def replay(w):
                require(w==record['x'][len(seen)],f'purchase {len(seen)+1}')
                seen.append(w)
                return record['y'][len(seen)-1]
            out = probe(replay)
            require(out==record,'forecast or accounting drift')
        else:
            out = {}
            for n in (16,32):
                out[str(n)] = select(stage,record['x'][:n],record['y'][:n])
                baseline = fits[g,k]['caps'][str(n)]
                for field,value in out[str(n)].items():
                    require(baseline[field]==value,f'{field} at {n}')
        return digest(canonical(out))

    def unit(g,k):
        sha,c = measure(check,g,k)
        return dict(g=g,k=k,sha=sha,cost=c)

    archive('replay-'+stage,buyer,unit)


if __name__=='__main__':
    run(*sys.argv[1:])
