"""Store the actual frozen executable and its complete description before judging."""
import json
import sys
from .acquire import measure, path, restart
from .decide import induce
from work.route import require


def fit_unit(buyer,g,k):
    inp = path('tapes',buyer,g,k)
    if not inp.is_file():
        raise ValueError('missing tape')
    tape = json.loads(inp.read_bytes())['data']
    caps = {}
    for n in (16,32):
        a = str(n)
        result,cost = measure(induce,tape['x'][:n],tape['y'][:n])
        if buyer=='pooled':
            require(result['models']['posterior']==tape['choices'][a],'lost replay')
            require(result['models']['full']==tape['work']['decisions'][a]['best_full'],'full replay')
        caps[a] = dict(result,cost=cost)
    return dict(g=g,k=k,buyer=buyer,caps=caps)


if __name__=='__main__':
    restart('fits',sys.argv[1],fit_unit)
