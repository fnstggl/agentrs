"""Paired acquisition with alternative state representations. Development."""
import json,time,sys,resource
import numpy as np
from . import coordinates as C
from .coordinate_fit import learn,practice
from .coordinate_trial import source,host,fit_check,kernel
from .graph import check


def pick(bases,rows):
    # Cold scorer uses group dictionaries instead of the active vote arrays.
    choices=[]
    for j,X in enumerate(bases):
        use=C.batch(X,rows)
        bins={}
        for x,y in rows:
            bins.setdefault(tuple(X[x,list(use)]),[0,0])[y]+=1
        mistakes=sum(min(v) for v in bins.values())
        choices.append((mistakes,len(bins) if mistakes==0 else 0,len(use),j,use))
    return min(choices)[-2:]


def acquire(bases,start,reply):
    features=[C.hypotheses(X) for X in bases]
    names=[(len(u),j,u) for j,(tests,codes) in enumerate(features) for u in tests]
    order=sorted(range(len(names)),key=names.__getitem__)
    names=[names[i] for i in order]
    codes=np.concatenate([c for t,c in features])[order]
    rows=list(start)
    trace=[]
    for _ in range(8):
        i,p,d,num=C.evaluate(names,codes,rows)
        d[[x for x,y in rows]]=-1
        x=int(d.argmax())
        trace.append([x,float(p[x]),float(d[x]),num,names[i][1:]])
        rows.append((x,reply(x)))
    return names[C.evaluate(names,codes,rows)[0]][1:],rows,trace


def panel(h,held=True):
    t=time.process_time()
    e,u,w,bill=source()
    _,targets,z=host(h,w)
    targets.update(keep=u[:,0],invert=1-u[:,0])
    Y=practice(z,np.random.default_rng([h,203]),96,held)
    source_time=time.process_time()-t
    tf=time.process_time()
    X,A,events=learn(Y,h)
    train_time=time.process_time()-tf
    def recovered(a):
        return sum(any(np.array_equal(col,row) for col in C.canonical(z).T) for row in a.T)
    missing=C.recover(Y)[1]
    bases=[u,X]
    shuffle=X[np.random.default_rng([h,86]).permutation(len(X))]
    items=[]
    for j in range(2):
        order=np.random.default_rng([h,13,j]).permutation(len(X)).tolist()
        def extend(rows):
            used={x for x,y in rows}
            check(len(used)==16)
            return rows+[(i,reply(i)) for i in order if i not in used][:16]
        for kind,y in targets.items():
            def reply(i):
                return int(y[i])
            start=[(i,reply(i)) for i in order[:8]]
            choice,rows,log=acquire(bases,start,reply)
            check(choice==pick(bases,rows))
            # Ablate the historical signal in the scorer but preserve the reader.
            script=C.script(X,start)
            blind=start+[(x,reply(x)) for x in script]
            rows,blind=extend(rows),extend(blind)
            groups={'live':bases,'ica':[u,A],'raw':[u],'scrambled':[u,shuffle],'blind':bases}
            selected={name:pick(space,(blind if name=='blind' else rows)[:16]) for name,space in groups.items()}
            cap={}
            for n in (16,32):
                data=rows[:n]
                def grade(space,item,block):
                    i,use=item
                    return dict(basis=i,**fit_check(e,space[i],use,block,y))
                r={name:grade(space,selected[name],blind[:n] if name=='blind' else data)
                   for name,space in groups.items()}
                r['restart']=grade(bases,pick(bases,data),data)
                i,use=choice
                r['cut']=grade(bases,(i,use[1:]),data)
                r['restore']=grade(bases,choice,data)
                check(r['restore']==r['live'])
                if n==16:
                    check(r['restart']==r['live'])
                cap[n]=dict(arms=r,kernel=kernel(Y,data,y))
            items.append(dict(j=j,kind=kind,rows=rows,blind=blind,trace=log,cap=cap))
    return dict(h=h,train=train_time,source=source_time,cpu=time.process_time()-t,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                source_calls=bill['calls'],source_moves=bill['moves'],history=Y.tolist(),words=w,
                before=recovered(A),after=recovered(X),old=missing,search=events,raw=u.tolist(),
                basis=X.tolist(),ica=A.tolist(),edges=e.tolist(),cases=items)


if __name__=='__main__':
    with open(sys.argv[2],'x') as f:
        print(json.dumps(panel(int(sys.argv[1]),"--pilot" not in sys.argv),separators=(',',':')),file=f)
