from lab.optics_host import make
from lab.quotient import *
for seed in [300,301]:
    episodes,first,cases,perm=make(seed)
    memory,errors,_=learn(episodes)
    print(seed,memory,errors,perm)
    old,new=map(Bank,algebra(memory))
    for name,y in cases.items():
        rows=[(j,int(y[j])) for j in first]
        trace=[]
        for k in range(24):
            j,stats,_=new.next(rows)
            rows.append((j,int(y[j])))
            if k in (7,23):
                if k==7:raw,_=new.choose(rows)
                w,inv,err=refit(raw,rows)
                pred=((2*counts(tuple(json.loads(raw)))-counts(tuple(json.loads(raw)))[511])@w>=0)^inv
                trace.append([raw,w,err,int(sum(pred!=y)),stats])
        print(name,trace)
