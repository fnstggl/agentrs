from incremental import *
from feasibility import practice
from time import process_time
import sys,json

def unit():
    for seed in [2011,2012]:
        p,x,y=practice(seed,5)
        tape=list(zip(x[:16].tolist(),y[:16].tolist()))
        a=Archive()
        for n in (8,12,16):a.extend(tape[:n],[])
        b=Index()
        b.extend(tape)
        clauses=b.collect()
        assert a.live=={key:m for _,_,key,m in clauses if key is not None}
        assert set(a.literal)==set(g for _,g,key,_ in clauses if key is None)
        c=Archive()
        c.extend(tape,[])
        assert c.live==a.live and c.ranked()==a.ranked()
        print(seed,'verified',len(clauses),'surviving masks and literals',a.work['checks'],c.work['checks'])
if __name__=='__main__':unit()
