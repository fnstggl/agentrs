"""Frozen pilot scripts left intact. This caller includes internal node growth."""
from lab.alias_graph import alias_space
from lab.merge_live import *
from .host import task,ALL
from .run import split
import time
def fork(prefix,offers,net,policies,buyer,meter,width=24):
    record=prefix.copy()
    pool={}
    ledger=Counter()
    stages=[]
    cut=False
    for at in (8,12,16):
        found=propose(record,net,width,ledger)
        pool.update(dict.fromkeys(found))
        if at==8:pool.update(dict.fromkeys(alias_space(found,prefix,ledger)))
        options,a,b,err=rank(list(pool),record,ledger)
        stages.append(dict(n=at,best=options[0],added=len(found),retained=len(pool)))
        if at==16:break
        for t in range(at,at+4):
            options,a,b,err=rank(list(pool),record,ledger)
            ids=offers[t-8]
            vals=predict(options,inputs(ids))*a[:,None]+b[:,None]
            ledger['forecast_rows']+=vals.size
            # Competing forecasts retain hypothesis identity, even on ties.
            eligible=err<=err[0]+.25
            A=np.rint(vals[eligible]).astype(int)
            if buyer=='blind':features=[settings(j) for j in ids]
            else:features=describe(A if buyer!='sever' else np.repeat(A[:1],len(A),axis=0))
            v=View(tuple((i,(j,)) for i,j in enumerate(ids)),Goal(0,0),
                   tuple((2,(i,)) for i in range(len(ids)))+(STOP,),(1,)*len(ids)+(0,),1)
            logits=investigate(policies[int(buyer=='blind')],features,v,lambda f,v,u:f[u[1][0]])
            act=max(logits,key=lambda u:(logits[u],u==STOP))
            # Stopping ends active selection. A matched passive stream fills
            # unused slots for fixed-count grading. No discounted evidence.
            cut=cut or act==STOP
            i=0 if cut else act[1][0]
            pre=dict(row=ids[i],passive=cut,maximum=float(max(logits.values())),
                     rivals=A[:,i].tolist(),best=options[0],
                     forecasts=hashlib.sha256(A.astype('<i4').tobytes()).hexdigest())
            record.append((ids[i],meter(pre)))
    return record,options[0],stages,ledger

def fast():
    net=train(89)[0]
    policies=practice(89+22222)
    for k in ('keep','mixed','double','join','delay','nested'):
        pre,y=task(8900,k)
        offers,_,ask=split(8900,pre)
        a=time.process_time()
        seen,t,s,b=fork(pre,offers,net,policies,'live',lambda f:int(y[f['row']]))
        values=predict([t],ALL)[0]
        idx,w=np.array(seen).T
        sign,off,_=fit(values[idx][None,:],w)
        print(k,round(time.process_time()-a,3),t,b,np.mean(y==np.rint(values*sign+off)),flush=True)
if __name__=='__main__':fast()
