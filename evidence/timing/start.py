from lab.merge_writer import *
from .host import ALL,task
import time
def pilot():
    net,_=train(21)
    for k in ['keep','reverse','reroute','mixed','double','join','delay','nested']:
        for rule in ['learned','correlation']:
            b=Counter()
            scores=[]
            t=time.process_time()
            for seed in range(120,128):
                pre,Y=task(seed,k)
                rng=np.random.default_rng(seed)
                ids=[i for i,y in pre]+rng.choice(np.setdiff1d(np.arange(4096),[i for i,y in pre]),8,replace=False).tolist()
                X,y=ALL[ids],Y[ids]
                plans=proposals(X,y,net,40,b,rule)
                p,a,c,e=select(plans,X,y)
                pred=predict(p[:1],ALL)[0]*a[0]+c[0]
                scores.append([e[0],np.mean(np.rint(pred)==Y)])
            print(k,rule,np.mean(scores,0),round(time.process_time()-t,3),b,flush=True)
if __name__=='__main__':pilot()
