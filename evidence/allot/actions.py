"""Rebuild both full fixed action bills rather than charging bytes alone."""
from .collect import read
from .design import schedule
from .host import costs
from work.route import require,canonical,commit_once
from .collect import ROOT


def totals(buyer):
    tapes = read('tapes',buyer)
    for v in tapes.values():
        x = v['data']['x']
        require(x==schedule(buyer),'buyer')
        for n in (16,32):
            require(costs(x[:n])==v['purchases'][str(n)],'price')
    return {n:{k:sum(r['purchases'][n][k] for r in tapes.values())
               for k in next(iter(tapes.values()))['purchases'][n]}
            for n in ('16','32')}


if __name__=='__main__':
    result = {b:totals(b) for b in ('blind','blocks')}
    print(result)
    commit_once(ROOT/'actions.json',canonical(result)+b'\n')
