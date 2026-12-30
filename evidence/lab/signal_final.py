from .signal_split import invent
"""Practice values for a retained coordinate, then fresh blinded deployment."""
import json,time,resource,sys
from random import Random
import numpy as np
from .signal_editor import signals,body,Bill,deploy,T,options,acquire,fit_addr,tables,check,generate
from .signal_world import words,host
from .contrast_panel import run
from .export import compile_table

KINDS=('inhibit','unequal','switch','keep','invert')
from .signal_trial import train,sever

def measure(h,i,k,model):
    a,o,d,test=words(h,i)
    w=a+o+d
    reader=host(h,i,k)
    ask=lambda j:reader(w[j])
    X=signals(w)
    weights=np.array(model['weights'])
    bill=Bill()
    idx,y,trace=acquire(X,ask)
    cs,f,surv=options(X,idx,y)
    bidx,by,btrace=acquire(X,ask,True)
    bc,bf,_=options(X,bidx,by)
    early,ef,_=options(X,idx,y,False)
    alt,ay,_=acquire(X,ask,expand=False)
    ac,af,_=options(X,alt,ay,False)
    best=int((f@weights).argmax())
    c=cs[best]
    # Actual selection from 16. Only the fit function sees subsequent labels for live.
    fixed,unmodified,edit=invent(w,idx,y,cs,bill)
    z,edge=sever(fixed,[(w[j],v) for j,v in zip(idx,y)])
    # When we made a real change undo that last assignment alone.
    if edit['edits']:
        s,u,old,new=edit['edits'][-1]
        z=[row[:] for row in fixed]
        check(z[s][u]==new)
        z[s][u]=old
        edge=[s,u,new]
    restore=[r[:] for r in z]
    restore[edge[0]][edge[1]]=edge[2]
    check(restore==fixed)
    plans={'uncut_pool':unmodified,'learned':body(c,bill),'early':body(early[int((ef@weights).argmax())],bill),
        'shortcut':body(ac[int((af@weights).argmax())],bill),'live':fixed,'cut':z,'restore':restore,'first':body(cs[0],bill),
        'random':body(Random(777*h+i).choice(cs),bill),
        'blind':body(bc[int((bf@weights).argmax())],bill),
        'forecast':body(cs[int(f[:,5].argmax())],bill)}
    late=list(map(reader,d))
    raw,log={},{}
    for n in (16,32):
        t=idx+list(range(56,56+n-16))
        labels=y+late[:n-16]
        # Independent from recipient state. All observations together.
        fresh,ff,nn=options(signals(w),t,labels)
        cold,_,cold_edit=invent(w,t,labels,fresh,bill)
        if n==16: check(cold==fixed)
        loss,_=tables(X[:,t],labels,2)
        library=body([int(loss.argmin())],bill)
        log[n]={}
        for arm,g in dict(**plans,cold=cold,cold_fit=body(fresh[int((ff@weights).argmax())],bill),library=library).items():
            r=list(zip([w[j] for j in t],labels))
            if arm=='shortcut': r=list(zip([w[j] for j in alt]+d[:n-16],ay+late[:n-16]))
            if arm=='blind': r=list(zip([w[j] for j in bidx]+d[:n-16],by+late[:n-16]))
            src=deploy(g,r)
            raw[n,arm]=src
            log[n][arm]=dict(g=g,head=json.loads(src)['nodes'][-1][2],size=len(src))
        check(raw[n,'live']==raw[n,'restore'])
    distinct=list(dict.fromkeys(raw.values()))
    ans=dict(zip(distinct,run(distinct,test),strict=True))
    goal=list(map(reader,test))
    for (n,name),src in raw.items():
        log[n][name]['correct']=sum(a==b for a,b in zip(ans[src],goal,strict=True))
    return dict(i=i,k=k,idx=idx,y=y,trace=trace,blind=bidx,by=by,late=late,alt=alt,ay=ay,
                count=surv,options=len(cs),chosen=cs[edit["origin"]],edit=edit,cold_edit=cold_edit,edge=edge,unique=len(distinct),
                bill=bill.totals,log=log)

def trial(h,n=16,reps=2):
    start=time.monotonic()
    policy=train(h,n)
    jobs=[measure(h,100+j,k,policy) for j in range(reps) for k in KINDS]
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    return dict(h=h,policy=policy,jobs=jobs,parent=time.process_time(),
                child=u.ru_utime+u.ru_stime,elapsed=time.monotonic()-start)

if __name__=='__main__':
    x=trial(int(sys.argv[1]),*map(int,sys.argv[3:]))
    with open(sys.argv[2],'x') as f: print(json.dumps(x,separators=(',',':')),file=f)
