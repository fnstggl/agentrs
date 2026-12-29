# end-to-end reproduction of arms, unseen labels overwritten by noise; own scoring
from lib import *
def arm(h,c,known,triples=False):
    (X,y,k,P,Z,I),new=world(h,c); yb=blind(y,N,k); t=time.process_time()
    where,_=DE.spots(X,yb,k,known,triples)
    e,w,p=DE.born(X,yb,k,where[:4],known,seed=1000*h+c,again=3)
    V=np.c_[np.stack([w(torch.as_tensor(DE.laid(s,known,X))).numpy() for s in p],1),X]
    out={'here':read(V,y,k,N)}
    for m in (32,128,1024):
        v=[]
        for q in new:
            u,s=DE.used(w,known,q[0],blind(q[1],m,q[2]),q[2],m,inputs=len(p[0])); v.append(read(np.c_[u,q[0]],q[1],q[2],m))
        out[str(m)]=float(np.mean(v))
    return out,e,time.process_time()-t
for h,c,name in ((7,0,'after 16'),(7,0,'scratch, triples'),(18,1,'after 16'),(18,1,'foreign')):
    known=None if 'scratch' in name else FO.words(W,h if name!='foreign' else (h+1)%24,'after 16')
    o,e,t=arm(h,c,known,'triples' in name); r=stored(h,c)
    print(h,c,name,{m:(round(o[m],4),r['loss'][name][m]) for m in o},'kept',round(e,4),r['kept'][name],'sec',round(t,1),flush=True)
