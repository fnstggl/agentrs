"""Writer, value of a new measurement and competing forecasts on one path."""
import hashlib
from .merge_writer import *
from .policy import Margins,investigate,STOP
from .schema import View,Goal

def orientation(x,y):
    # Compare both calibrations when simple effects point down.
    return 9-y if np.dot(x.sum(1)-x.sum(1).mean(),y-y.mean())<0 else y

def propose(data,net,width,bill,rule='learned'):
    ids,y=np.asarray(data).T
    X=inputs(ids)
    return proposals(X,orientation(X,y),net,width,bill,rule)

def rank(bank,data,bill):
    ids,y=np.asarray(data).T
    bill['ranked']+=len(bank)
    p,a,b,err=select(bank,inputs(ids),y,32)
    return p,a,b,err

def describe(A):
    # C08 features expose split quality and dependence on the incumbent.
    a=A[0]
    return [(('distinct',min(6,len(set(col)))),('minority',int((col!=ref).mean()*4)),
             ('range',min(6,int(np.ptp(col)))),('spread',min(6,int(np.std(col)*3))))
             for ref,col in zip(a,A.T)]

def practice(seed):
    # Learn improvement in held-out refit quality on self-written tasks.
    # Compare matched alternative queries. Blind sees only the setting.
    rng=np.random.default_rng(seed)
    full=[];blind=[]
    for _ in range(160):
        def write():
            a=list(map(int,rng.permutation(6)[:rng.integers(3,6)]))
            while len(a)>1:
                a.append(canonical(rng.integers(4),a.pop(),a.pop()))
            return a[0]
        trees=[write() for _ in range(20)]
        ids=rng.choice(4096,88,replace=False)
        y=predict(trees,inputs(ids))
        t=rng.integers(len(trees))
        errors=(y[:,:8]-y[t,:8])**2
        # Do not include exact generating tree as a candidate.
        loss=errors.sum(1)
        loss[t]=10**8
        top=loss.argsort()[:12]
        base=top[0]
        scores=(y[:,24:]==y[t,24:]).mean(1)
        choice=(loss[:,None]+(y[:,8:24]-y[t,8:24])**2).argmin(0)
        feats=describe(y[top,8:24])
        for row,f,j in zip(ids[8:24],feats,choice):
            delta=float(scores[j]-scores[base])
            full.append((f,delta));blind.append((settings(int(row)),delta))
    return Margins().fit(full),Margins().fit(blind)

def settings(j):
    x=inputs(j)
    return (('sum',int(x.sum())),('variety',len(set(x))),('ends',int(((x==0)|(x==3)).sum())))

def live(prefix,offers,net,policies,buyer,meter,width=24):
    record=prefix.copy()
    pool={}
    ledger=Counter()
    stages=[]
    cut=False
    for at in (8,12,16):
        found=propose(record,net,width,ledger)
        pool.update(dict.fromkeys(found))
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
