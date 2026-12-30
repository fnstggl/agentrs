"""Same acquired representation, one policy intervention. See coordinates/value_plan.md."""
from .coordinate_panel import pick,acquire
from .coordinate_value import buy
from .coordinate_trial import host,source,fit_check,kernel
from .coordinate_fit import learn,practice
from .coordinates import script
from .graph import check
import json,sys,time,resource
import numpy as np

MODES=('live','cut','mixture','variance','coverage')


def get(h):
    t0=time.process_time()
    e,u,w,bill=source()
    _,tasks,z=host(h,w)
    tasks.update(keep=u[:,0],invert=1-u[:,0])
    Y=practice(z,np.random.default_rng([h,203]),96,True)
    X,A,events=learn(Y,h)
    bases=[u,X]
    training=time.process_time()-t0
    items=[]
    for j in range(2):
        order=np.random.default_rng([h,13,j]).permutation(len(u)).tolist()
        for kind in ('three','switch','majority','keep','invert','unrelated'):
            def ask(i):
                return int(tasks[kind][i])
            opening=[(i,ask(i)) for i in order[:8]]
            paths={}
            for mode in MODES:
                start=time.process_time()
                if mode=='coverage':
                    trace=script(X,opening)
                    rows=opening+[(x,ask(x)) for x in trace]
                    selection=pick(bases,rows)
                elif mode=='variance':
                    selection,rows,trace=acquire(bases,opening,ask)
                else:
                    selection,rows,trace=buy(bases,opening,ask,mode)
                cpu=time.process_time()-start
                check(len(set(i for i,b in rows))==16)
                rows=rows+[(x,ask(x)) for x in order if x not in {v for v,b in rows}][:16]
                paths[mode]=dict(trace=trace,selection=selection,rows=rows,cpu=cpu)
            scores={}
            for n in (16,32):
                def grade(item,rows):
                    b,use=item
                    return dict(basis=b,**fit_check(e,bases[b],use,rows,tasks[kind]))
                results={name:grade(r['selection'],r['rows'][:n]) for name,r in paths.items()}
                chosen=paths['live']['selection']
                data=paths['live']['rows'][:n]
                results['restart']=grade(pick(bases,data),data)
                if n==16:
                    check(results['restart']==results['live'])
                i,use=chosen
                results['remove']=grade((i,use[1:]),data)
                results['restore']=grade(chosen,data)
                check(results['restore']==results['live'])
                scores[n]=dict(arms=results,kernel=kernel(Y,data,tasks[kind]))
            items.append(dict(j=j,kind=kind,paths=paths,scores=scores))
    return dict(h=h,cpu=time.process_time()-t0,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                source_calls=bill['calls'],source_moves=bill['moves'],setup=training,words=w,
                raw=u.tolist(),basis=X.tolist(),edges=e.tolist(),search=events,records=items)


if __name__=='__main__':
    with open(sys.argv[2],'x') as f:
        print(json.dumps(get(int(sys.argv[1])),separators=(',',':')),file=f)
