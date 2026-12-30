from collections import Counter
import numpy as np
from .bench import X,D,initial,source
from .laws import learn
from lab.circuit_induce import catalogue,symbols,match,normed,value
from time import process_time

def pilot():
    lib,w=learn()
    print(lib,dict(w),flush=True)
    start=process_time()
    trees,table=catalogue(lib,D)
    print('shapes',len(trees),'cpu',process_time()-start,flush=True)
    for h in range(133,141):
        ids=initial(h)
        t,y=source(h)[0]
        partial=[(i,{}) for i in range(len(trees))]
        a=[]
        for col in range(D):
            row=1<<(D-1-col)
            if row not in ids and len(ids)<16:ids.append(row)
        for row,z in zip(X[ids],normed(y[ids])):
            if sum(row==4)==1:
                partial=match(partial,int(row.argmax()),z,table,2.2e-6/abs(y[-1]-y[0]),w)
                a.append(len(partial))
        t0=process_time()
        m=Counter()
        choices=symbols(lib,trees,D,table,X[ids],y[ids],m)
        print(h,a,dict(m),len(choices),max([np.max(abs((value(lib,q,X)/value(lib,q,X)[0]-1)/3-(y-y[0])/(y[-1]-y[0]))) for q in choices],default=None),process_time()-t0,flush=True)
if __name__=='__main__':pilot()
