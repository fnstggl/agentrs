"""Separate reconstruction of tapes, cut and scoring. Run from evidence directory."""
import json,sys
from itertools import product
from pathlib import Path
import numpy as np
from .contour_host import history,questions,KINDS
from .decide import structural
from .graph import check

def pins(t):
    return {t} if type(t)==int else pins(t[1])|pins(t[2])

def read(T,t,x,drop=None):
    if type(t)==int:return 0 if t==drop else x[t]
    k,a,b=t
    return T[k][read(T,a,x,drop)][read(T,b,x,drop)]

def rows(data,ids):
    X,pools,tail=data
    r=X.copy()
    for pool,off,n in zip(pools,[0,2,4],[2,2,4]):
        avail=pool.copy()
        for i in ids[off:off+n]:r.append(avail.pop(i%len(avail)))
    r.extend(tail)
    check(len(r)==len(set(map(tuple,r)))==32)
    return r

def memory(row,cal,job):
    A=[[[cal(k,i,j) for j in range(11)] for i in range(11)] for k in range(3)]
    for line in row['practice']:
        i=len(A)-3
        data,y,_=job(i,'keep' if not i else 'second')
        table=[A[k] for k in line['ids']]
        t=line['tree']
        X=rows(data,[q[0] for q in line['events']])
        check(line['Y']==list(map(y,X)))
        check(line['ok']==all(read(table,t,x)==y(x) for x in X))
        if line['ok'] and len(pins(t))==2:
            a,b=sorted(pins(t))
            h=[[read(table,t,{a:x,b:z}) for z in range(11)] for x in range(11)]
            if h not in A and h==list(map(list,zip(*h))):A.append(h)
    if row['failed']:return [[[0]*11 for _ in range(11)]]
    T=A[3:]
    check(len(T)==2)
    codes=list(zip(*row['cuts']))
    check(len(set(codes))==11)
    for g in T:
        for c in row['cuts']:
            check(len({(c[i],c[j],c[g[i][j]]) for i,j in product(range(11),repeat=2)})==4)
    return T

def exact(T,t,flip,fn,abc):
    use=sorted(set(abc)|pins(t))
    for v in product(range(11),repeat=len(use)):
        x=dict(zip(use,v))
        u=read(T,t,x)
        if (10-u if flip else u)!=fn(x):return False
    return True

def verify(row):
    s=row['seed']
    cal,job=history(s)
    T=memory(row,cal,job)
    for kind in KINDS:
        h=row['jobs'][kind]
        data,y,abc=job(9,kind)
        X=rows(data,[q[0] for q in h['trace']])
        B=rows(data,row['schedule'])
        check(list(map(y,X))==h['labels'])
        check(len(set(map(tuple,X[:16]+B[:16])))==h['cross']['union'])
        check(not set(map(tuple,X+B))&set(map(tuple,questions(s,9))))
        for name in h['arms']:
            t=h['trees']['own' if name=='cut' else name]
            drop=None
            if name=='cut':
                use=sorted(pins(t))
                extra=sorted(pins(t)-pins(h['trees']['old']))
                drop=(extra or use)[0]
                pos=use.index(drop)
                # Four counter/input nodes, then five nodes per register.
                check(h['cut']==[8+5*pos,7+5*pos])
            def score(buf,n):
                hits=sum(read(T,t,x,drop)==y(x) for x in buf[:n])
                inv=sum(10-read(T,t,x,drop)==y(x) for x in buf[:n])>hits
                correct=sum((10-u if inv else u)==y(x) for x in questions(s,9) for u in [read(T,t,x,drop)])
                return [int(inv),correct]
            for j,n in enumerate((16,32)):
                if name.endswith(str(48-n)):continue
                check(score(B if name=='blind' else X,n)==h['arms'][name][j])
            if name in ('own','blind'):
                check(score(X if name=='blind' else B,16)==h['cross'][name])
            if name in ('own','library16','library32','restart16','restart32','blind'):
                h.setdefault('universal',{})[name]=[int(exact(T,t,q[0],y,abc)) if q and q[1]==64 else 0 for q in h['arms'][name]]
    a,b=[row['jobs'][k] for k in KINDS[:2]]
    check(a['labels'][:8]==b['labels'][:8] and a['trace'][0]==b['trace'][0])

def report(folder):
    rows=[json.loads(Path(folder,f'{i}.json').read_text()) for i in range(97820,97844)]
    for s,r in enumerate(rows,97820):
        check(r['seed']==s)
        verify(r)
    boot=np.random.default_rng(152).integers(len(rows),size=(20000,len(rows)))
    def ci(a):
        return [round(float(v),7) for v in [a.mean(),*np.quantile(a[boot].mean(1),[.025,.975])]]
    jobs=[r['jobs'][k] for r in rows for k in KINDS]
    out=dict(histories=len(rows),failed=sum(r['failed'] for r in rows),
             VMs=sum(h['VMs'] for h in jobs),rejected=sum(not q['ok'] for r in rows for q in r['practice']),
             cpu={k:sum(r[k] for r in rows) for k in ('parent','child','training','prior_cpu')},
             changed_schedule=sum([u[0] for u in h['trace']]!=r['schedule'] for r in rows for h in r['jobs'].values()),
             changed_twins=sum(r['jobs']['center']['trace']!=r['jobs']['alternate']['trace'] for r in rows),
             mean_cross_labels=np.mean([q['cross']['union'] for q in jobs]),
             ms_search=dict(online=1000*np.mean([h['online'] for h in jobs]),
                       **{a+n:1000*np.mean([h['cost'][n][i] for h in jobs]) for a,i in [('restart',3),('library',4)] for n in ('16','32')}))
    harms=[]
    for kind in ('keep','relabel'):
        for j in (0,1):
            harms.append(ci(np.array([(r['jobs'][kind]['arms']['old'][j][1]-r['jobs'][kind]['arms']['own'][j][1])/64 for r in rows]))[2])
    out['harm_upper']=harms
    for typ,group in [('median',KINDS[:2])]+[(k,[k]) for k in KINDS[2:]]:
        data=out[typ]={}
        for j,n in enumerate(('16','32')):
            def key(a):return a+n if a in ('library','restart') else a
            def scores(a):
                return np.array([np.mean([r['jobs'][k]['arms'][key(a)][j][1]/64 for k in group]) for r in rows])
            qs={a:scores(a) for a in ('own','restart','library','blind','old','shallow','cut')}
            data[n]=dict(accuracy={a:float(x.mean()) for a,x in qs.items()},
                         exact={a:sum(r['jobs'][k]['universal'][key(a)][j] for r in rows for k in group) for a in ('own','restart','library','blind')},
                         contrast={a:ci(qs['own']-x) for a,x in qs.items() if a!='own'},
                         crossed={a:np.mean([r['jobs'][k]['cross'][a][1]/64 for r in rows for k in group]) for a in ('own','blind')})
        if typ in ('median','branch'):
            def lo(a):return [data[n]['contrast'][a][1] for n in ('16','32')]
            edge=min(lo('cut'))>0 and all(data[n]['accuracy']['cut']<=data[n]['accuracy']['library'] for n in ('16','32'))
            data['passes']=structural(lo('restart'),lo('library'),harms,edge) and min(lo('old')+lo('blind'))>0
    out['gate']=bool(out['median']['passes'] and out['branch']['passes'])
    return out

if __name__=='__main__':print(json.dumps(report(sys.argv[1]),indent=1))
