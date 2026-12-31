"""Check whether a distinct direct reconstruction leaves any possible goal gain."""
from pathlib import Path
import resource
import sys
import numpy as np
from work.route import canonical,digest,commit_once
from lab.causal_mark import build,infer,MODES
from lab.graph import Program,check
from lab.integer_batch import run
from rollup.practice import now,since
from .fixture import orders,evaluate,simple,stress,calibration,witnesses


def screen():
    check(len(list(orders()))==19)
    graphs,locks = {},{}
    for k in MODES:
        vm = build(k)
        graphs[k] = Program.load(vm.dump())
        for sign in (0,1):
            replies = [evaluate(k,q)^sign for q in calibration()]
            chosen,flag = infer(replies)
            check(chosen==k and flag==sign)
            locks[f'{k}-{sign}'] = dict(x=calibration(),y=replies,mode=chosen,sign=flag,
                        sha=digest(graphs[chosen].dump().encode()),cells=len(vm.initial),nodes=len(vm.ops))
    out = {}
    for n in (1,2,3,4,16):
        words = list(stress()) if n==16 else list(simple(n))
        check(len(words)==(256 if n==16 else 19*8*3**n))
        for k,vm in graphs.items():
            z = run(vm,words)
            expected = [[evaluate(k,w[:i]) for i in range(1,n+1)] for w in words]
            check(z.tolist()==expected)
            out[f'{n}-{k}'] = dict(traces=len(words),prefixes=z.size,hits=int(z[:,-1].sum()),
                                  inputs=digest(np.array(words,dtype='<u2').tobytes()),
                                  predictions=digest(z.astype('u1').tobytes()))
    examples = {}
    for k,q in witnesses().items():
        start = run(graphs['arrival'],q)
        target = run(graphs[k],q)
        check(start[0].tolist()==start[1].tolist()==[0,1])
        check(target[0,0]==target[1,0]==0 and target[0,1]!=target[1,1])
        examples[k] = dict(words=q,initial=start.tolist(),target=target.tolist())
    files = ('replica/falsifier.md','replica/fixture.py','replica/screen.py','lab/causal_mark.py',
             'lab/integer_batch.py','lab/graph.py','bookflow/compile.py')
    return dict(source={p:digest(Path(p).read_bytes()) for p in files},locks=locks,tests=out,witnesses=examples)


if __name__=='__main__':
    t = now()
    data = screen()
    bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical([data,bill])+b'\n')
        print(digest(canonical(data)),bill)
    else:
        print(canonical(data).decode())
