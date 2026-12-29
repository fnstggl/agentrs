from study import generate
import numpy as np
import time
from effect import *

if __name__=='__main__':
    for name in ['practice','sqlite','relay','parity','noise']:
        start=time.process_time()
        X,Y=generate(name,99,256)
        p,loss=learn(X[:,:16],Y[:,:16],242,steps=300)
        x,y=generate(name,321,128)
        net=Network(p,x)
        tr=[]
        for i in range(9):
            z=net.forecast()[:,20:]
            tr.append(-np.log(np.take_along_axis(z,y[:,20:,None],2)).mean())
            net.see(np.full(len(y),i),y[:,i])
        print(name,np.round(loss,3),np.round(tr,3),round(time.process_time()-start,2),flush=True)
