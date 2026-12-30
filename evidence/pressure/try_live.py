from lab.pressure_live import *
from lab.pressure_host import instrument,setup,test
from lab.pressure_proof import minimal,counter
for s in range(210,220):
    for k in ('confirm','retry'):
        b,fn,G,j=instrument(s,k)
        m,X,Y,ev,bill=rollout(s,b,fn,setup(s))
        w=counter(G[1:],j-1,k,m,list(range(5)),b)
        if w:
            check(fn(w)!=list((say(m,[w])+responses([b],[w])[0])[0]))
        print(s,k, minimal(G[1:],j-1,k),len(m[2][0]),w,[q[8] for q in ev],sum(q[3]+q[7][2] for q in ev),flush=True)
