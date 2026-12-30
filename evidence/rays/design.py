from lab.ray_policy import *
from lab.quotient import Bank,algebra,meet,learn
from lab.optics_host import make
for seed in (300,301):
    eps,first,cases,perm=make(seed)
    mem=learn(eps)[0]
    g=meet(*mem)
    bank=Bank(algebra(mem)[1])
    for case,y in cases.items():
        rows,trace,status,_=investigate(g,bank,first,lambda j:int(y[j]))
        def report(n):
            p,k=deploy(g,rows[:n])
            return k,int(sum(p.run([i])[0]!=v for i,v in enumerate(y)))
        print(seed,case,status,len(rows),report(16),report(32),sum(t[1]=='challenge' for t in trace),flush=True)
