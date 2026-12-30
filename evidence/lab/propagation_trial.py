"""Development experiment. Terminal readings only. Fresh refits in the typed VM."""
import json,time,sys,resource
from .propagate import Editor,features,refit,emit,pulse,safe,simple
from .propagation_host import host,goals,KINDS
from .graph import check,Program
import numpy as np

def buy(ask,blind=False):
    e=Editor()
    records=[((),ask(()))]
    log=[]
    for at in range(1,32):
        if at==16:
            a=e.lock()
            bill=e.cost()
        if 8<=at<16:
            j,trace=e.choose(blind)
            log.append(trace)
        else:
            j=min(range(3),key=lambda k:len(e.rows[k]))
        w=pulse(j+1,len(e.rows[j]))
        y=ask(w)
        records.append((w,y))
        e.hear(j,y)
    return a,records,log,bill

def direct(rows):
    # Separate conventional batch system identification by stacked least squares.
    # An unrestricted FIR (memorized finite impulse response) is the fallback.
    r=[[y for w,y in rows if w and w[0]==j] for j in (1,2,3)]
    for d in range(1,min(map(len,r))+1):
        pairs=[(v[i-d:i],v[i]) for v in r for i in range(d,len(v))]
        if not pairs:
            break
        A,b=map(np.array,zip(*pairs))
        x=np.linalg.lstsq(A,b,rcond=None)[0]
        a=tuple(np.rint(x).astype(int).tolist())
        if (A@a==b).all() and safe(a):
            return a
    return (0,)*max(map(len,r))

def graph_key(p):
    obj=json.loads(p.dump())
    # 2 final nodes per registered cell. Keep the skeleton, erase the coefficients.
    for t in obj['nodes'][-2*len(obj['initial'])::2]:
        check(t[0]=='affine')
        t[2]=0
    return obj

def grade(a,rows,tests,y):
    head=refit(a,rows)
    p=Program.load(emit(a,head).dump())
    # Use the actual VM at every endpoint, including the last symbol's update.
    pred=[p.run(x+(0,))[-1] for x in tests]
    return dict(a=list(a),head=head,correct=sum(v==b for v,b in zip(pred,y)),
                abs_error=sum(abs(v-b) for v,b in zip(pred,y)),bytes=len(p.dump()),
                ops=len(p.ops)),p

def trial(seed,kind):
    ask=host(seed,kind)
    data={}
    for key in ('live','blind'):
        t=time.process_time()
        a,rows,trace,bill=buy(ask,key=='blind')
        data[key]=dict(a=a,rows=rows,trace=trace,bill=bill,cpu=time.process_time()-t)
    check(data['live']['rows'][:8]==data['blind']['rows'][:8])
    tests=goals(seed)
    answers=list(map(ask,tests))
    scores={}
    frozen={}
    a=data['live']['a']
    # Sever all outgoing coefficient links of the oldest age, then refit.
    cut=(0,)*len(a)
    for n in (16,32):
        r=data['live']['rows'][:n]
        e=Editor()
        for word,y in r[1:]:
            e.hear(word[0]-1,y)
        arms=dict(live=a,blind=data['blind']['a'],restart=direct(r),replay=e.lock(),
                  static=(1,),finite=(0,)*max(len(w) for w,v in r),cut=cut,restore=a)
        q={}
        for k,b in arms.items():
            fitrows=data['blind']['rows'][:n] if k=='blind' else r
            t=time.process_time()
            row,p=grade(b,fitrows,tests,answers)
            row['cpu']=time.process_time()-t
            q[k]=row
            if n==16:
                frozen[k]=graph_key(p)
            if k in ('live','blind','static','cut','restore'):
                check(graph_key(p)==frozen[k])
        check(q['live']['correct']==q['restore']['correct'])
        scores[n]=q
    return dict(seed=seed,kind=kind,data=data,scores=scores)

if __name__=='__main__':
    s=int(sys.argv[1])
    t=time.process_time()
    rec=[trial(s,k) for k in KINDS]
    check(rec[0]['data']['live']['rows'][:8]==rec[1]['data']['live']['rows'][:8])
    check(rec[0]['data']['live']['trace'][0]==rec[1]['data']['live']['trace'][0])
    with open(sys.argv[2],'x') as f:
        print(json.dumps(dict(records=rec,cpu=time.process_time()-t,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),separators=(',',':')),file=f)
