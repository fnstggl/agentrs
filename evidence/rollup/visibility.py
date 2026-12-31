"""Assessment-only memory challenges and paired SQL/VM checks on development clones."""
from random import Random
import json
import numpy as np
from lab.rollup import build, predict, trace, check
from .source import systems, labels, initial, port
from work.route import canonical, digest


def draw(r):
    return [[r.randrange(-3,4) for _ in range(6)] for _ in range(8)]


def diagnose(g):
    rng = Random(8761710+g)
    lots = []
    for _ in range(16):
        a,b = draw(rng),draw(rng)
        b[-1] = a[-1][:]
        lots.extend((a,b))
    dense_rng = Random(8461710+g)
    dense = [initial(0),initial(1)]+[draw(dense_rng) for _ in range(30)]
    diagnoses, responses = {}, {}
    for kind, system in systems(g).items():
        block = []
        for subset in (lots[:16],lots[16:]):
            ask = port(system)
            block.extend([ask(initial(0)),ask(initial(1))])
            block.extend(ask(part) for part in subset)
        all_lots = [*dense[:2],*lots[:16],*dense[:2],*lots[16:]]
        check(labels(system,all_lots) == block)
        tree, sign = system
        vm = build(tree)
        ans = predict(vm.dump(),all_lots)
        check((sign*ans).tolist() == block and np.array_equal(ans,trace(tree,np.array(all_lots))))
        paired = block[2:18]+block[20:]
        hits = [i for i in range(16) if paired[2*i][-1]!=paired[2*i+1][-1]]
        witness = None
        if hits:
            j = 2*hits[0]
            witness = [lots[j:j+2],paired[j:j+2]]
        diagnostics = dict(replies=paired, memory=hits, witness=witness,
                           vm=digest(vm.dump().encode()), nodes=len(vm.ops),
                           size=len(vm.dump().encode()), cells=len(vm.initial))
        diagnoses[kind] = diagnostics
        if kind in ('branch','path'):
            ask = port(system)
            responses[kind] = [ask(part) for part in dense]
    separate = [j+1 for j, (a,b) in enumerate(zip(responses['branch'],responses['path'],strict=True))
                if a!=b]
    return dict(inputs=digest(canonical(lots)),cases=diagnoses,twin=responses,
                first=min(separate,default=None),clone_lots=5*36+64)


if __name__ == '__main__':
    print(json.dumps([diagnose(g) for g in range(16)],sort_keys=True,separators=(',',':')))
