"""An engineering witness only. Inputs are sampled serial words of packed bits.
The target uses whole integers. The learner sees a symbol and a response bit per tick.
"""
from collections import Counter
import json,random
from pathlib import Path
from lab.delayed_residual import infer,emit,Program,check

def answer(word,weights):
    values=[sum(((x>>i)&1)<<t for t,x in enumerate(word)) for i in range(3)]
    number=sum(c*v for c,v in zip(weights,values))
    return [(number>>t)&1 for t in range(len(word))]

def samples(seed,weights,n,length):
    r=random.Random(seed)
    for j in range(n):
        w=[j%8]+[r.randrange(8) for _ in range(length-1)]
        yield w,answer(w,weights)

def trial(weights,ops,s=832):
    a=list(samples(s,weights,16,24))
    m,w=infer(a,ops,8)
    if m is None:return None,dict(w)
    vm=Program.load(emit(m))
    check(all(vm.run(x)==y for x,y in a))
    cases=list(samples(106700+s,weights,64,128))
    return len(m[0])-1,dict(w),sum(vm.run(x)==y for x,y in cases)

if __name__=='__main__':
    cells=json.loads(Path('counts2/fresh/192860_parity.json').read_text())['acquired']
    for weights in [(1,0,0),(1,1,0),(1,1,1),(1,-1,0),(1,2,0),(1,2,1),(1,1,-1),(1,3,0)]:
        print(weights,trial(weights,cells),trial(weights,[8,14]),flush=True)
