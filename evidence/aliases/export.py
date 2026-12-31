"""Commit the first program for each condition with no goal access."""
import sys
import torch
from .acquire import ROOT, read, restart, measure
from .train import writer, fingerprint
from .compose import write
from work.route import canonical, commit_once


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return dict(initial=writer('true',0),p100=writer('true',100),
                p1000=writer('true',600),live=writer('true',3000),shuffle=writer('shuffle',3000))


def main(buyer):
    writers,init = measure(setup)
    tapes = {(r['g'],r['k']):r['data'] for r in read('tapes',buyer)}
    def unit(buyer,g,k):
        t = tapes[g,k]
        caps = {}
        for n in (16,32):
            result,cost = measure(write,t['x'][:n],t['y'][:n],writers)
            caps[str(n)] = dict(result,cost=cost)
        return dict(g=g,k=k,buyer=buyer,caps=caps)
    file = ROOT/f'setup-{buyer}.json'
    if not file.exists():
        commit_once(file,canonical(dict(cost=init,weights={a:fingerprint(w) for a,w in writers.items()}))+b'\n')
    restart('emitted',buyer,unit)


if __name__=='__main__':
    main(sys.argv[1])
