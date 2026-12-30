"""Single public acquisition loop. Host code supplies only a terminal bit."""
import json,sys,time,resource,subprocess
from pathlib import Path
from hashlib import sha256
import numpy as np
from .tread import (Words,Bank,Belief,calibrate,fit,select,posterior_from_zero,
                    library,sever)
from .graph import check
from .worlds.tread import device,read


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def practice(h):
    clock=time.process_time_ns()
    bill=dict(resets=0,moves=0)
    def query(w):
        bill['resets']+=1
        bill['moves']+=len(w)
        return read(d,w)
    rng=np.random.default_rng([h,177])
    d=device(h,-1,'keep')
    words=Words(calibrate(query,rng))
    data=[]
    for j in range(48):
        d=device(h,-j-2,'keep' if j%4==0 else 'practice')
        data.append(words.learn(query))
    b=Bank(words,data[:16])
    rows=[]
    for _,labels in data[16:]:
        order=rng.permutation(words.n)
        t=Belief(b)
        for a in order[:8]:
            t.add(a,labels[a])
        for _ in range(8):
            a,_=t.buy()
            t.add(a,labels[a])
        tail=[int(x) for x in order[8:] if x not in {a for a,_ in t.rows}][:16]
        rows.append((t,labels,[(x,int(labels[x])) for x in tail]))
    theta=fit(rows)
    # Learn an open-loop sequence maximizing separation of distinct
    # practice worlds, with a credit for visiting unseen locations.
    labels=np.array([labels for _,labels in data[16:]])
    maps=words.tables([k for k,_ in data[16:]])
    b.script=[]
    same=np.triu(np.ones((len(labels),len(labels)),bool),1)
    occupied=np.zeros((len(labels),b.states),bool)
    for _ in range(16):
        l,r=np.nonzero(same)
        score=(labels[l]!=labels[r]).sum(0).astype(float)
        score+=.25*(~np.take_along_axis(occupied,maps,axis=1)).sum(0)
        score[b.script]=-1
        a=int(score.argmax())
        b.script.append(a)
        same &= labels[:,a,None]==labels[:,a]
        occupied[np.arange(len(labels)),maps[:,a]]=True
    b.archive=words.tables(sorted({k for k,_ in data}))
    bill.update(script=b.script,historical=len(b.archive))
    bill.update(learned_period=words.k,grammar_proposals=b.attempts,
        unique=len(b.ids),library=len(b.library),updates=len(rows),
        cpu_ns=time.process_time_ns()-clock,theta=theta.tolist(),
        kept_array_bytes=sum(v.nbytes for obj in [b,words] for v in vars(obj).values()
                             if isinstance(v,np.ndarray)))
    return b,theta,bill


def snap(t):
    return digest([t.rows,t.ids.tolist(),t.obs.tolist()])


def acquire(b,theta,rng,ask,emit,buy=True,policy=Belief.buy):
    # No terrain, device handle, exam, grade or variant available here.
    t=Belief(b)
    order=list(map(int,rng.permutation(b.w.n)))
    clocks={}
    tic=time.process_time_ns()
    for a in order[:8]:
        t.add(a,ask(b.w.words[a]))
    checkpoint=snap(t)
    for j in range(8):
        a,info=policy(t)
        if not buy:
            a=next(v for v in b.script if v not in {x for x,_ in t.rows})
        emit(dict(a=a,forecasts=info if buy else None,step=j+8))
        t.add(a,ask(b.w.words[a]))
    clocks['acquisition']=time.process_time_ns()-tic
    graphs={}
    trace={}
    def export(k):
        tic=time.process_time_ns()
        sel,meta,pool=select(t,theta)
        clocks[f'live_export{k}']=time.process_time_ns()-tic
        trace[str(k)]=dict(**meta,work=t.work,remaining=t.ids.tolist())
        if k==16:
            graphs.update(sel)
            graphs['random']=b.w.table(pool['maps'][int(rng.integers(len(pool['maps'])))])
            graphs['cut'],graphs['restored'],trace['edge']=sever(sel['learned'],
                       [(b.w.words[x],y) for x,y in t.rows])
            for i in range(2):
                graphs['parent'+str(i)]=b.w.table(b.maps[meta['source'][i%len(meta['source'])]])
            graphs['anchor']=b.w.table(b.maps[b.anchor])
            graphs['library16']=library(b,t.rows)
            trace['frozen']=digest(sel['learned'])
            # Replay eight old answers for search only. Real paid data for fit.
            alt=Belief(b)
            for a,y in t.rows[:8]*2:
                alt.add(a,y)
            graphs['repeat']=select(alt,theta)[0]['learned']
        tic=time.process_time_ns()
        restart=posterior_from_zero(b,t.rows)
        fresh,details,_=select(restart,theta)
        clocks[f'batch{k}']=time.process_time_ns()-tic
        check(snap(restart)==snap(t) and fresh==sel and details==meta)
        trace[str(k)]['batch_work']=restart.work
        graphs[f'batch{k}']=fresh['learned']
        graphs[f'point{k}']=fresh['expected']
        # Replay exact buyer and updates from reset, including forecast work.
        tic=time.process_time_ns()
        scratch=Belief(b)
        for j,(x,y) in enumerate(t.rows):
            if 8<=j<16:
                a,_=policy(scratch)
                if buy:
                    check(x==a)
            scratch.add(x,y)
        cold,_,_=select(scratch,theta)
        clocks[f'replay{k}']=time.process_time_ns()-tic
        check(cold==sel and snap(scratch)==snap(t))
        graphs[f'replay{k}']=cold['learned']
    export(16)
    tail=[a for a in order if a not in {x for x,_ in t.rows}][:16]
    tic=time.process_time_ns()
    for a in tail:
        t.add(a,ask(b.w.words[a]))
    clocks['followup']=time.process_time_ns()-tic
    graphs['library32']=library(b,t.rows)
    export(32)
    check(digest(graphs['learned'])==trace['frozen'])
    trace.update(timing=clocks,root=checkpoint)
    return graphs,trace


def job(b,theta,h,j,kind,buy=True,policy=Belief.buy):
    target=device(h,j,kind)
    rows=[]
    trace=[]
    def ask(w):
        if 8<=len(rows)<16:
            check(len(trace)==len(rows)-7 and b.w.words[trace[-1]['a']]==w)
        y=read(target,w)
        rows.append([list(w),y])
        return y
    graphs,meta=acquire(b,theta,np.random.default_rng([h,j,998]),ask,trace.append,buy,policy)
    # Independent long journeys, one per count residue. Each includes
    # a full circuit by a randomly selected command and is shuffled.
    rng=np.random.default_rng([h,j,222])
    exam=[rng.permutation(w+(int(rng.integers(4)),)*4).tolist() for w in b.w.words]
    check(len(rows)==32 and len(set(tuple(w) for w,_ in rows))==32)
    payload=dict(history=h,job=j,kind=kind,rows=rows,exam=exam,graphs=graphs,
                 only16=['batch16','point16','replay16','library16'],
                 only32=['batch32','point32','replay32','library32'])
    return dict(payload=payload,trace=trace,meta=meta,buy=buy)


def run(h,out):
    b,theta,bill=practice(h)
    with open(out,'x') as f:
        print(json.dumps(bill),file=f,flush=True)
        for j in range(4):
            for kind in ('keep','relabel','two','three'):
                live=job(b,theta,h,j,kind)
                print(json.dumps(live,separators=(',',':')),file=f,flush=True)
                blind=job(b,theta,h,j,kind,False)
                check(live['meta']['root']==blind['meta']['root'])
                print(json.dumps(blind,separators=(',',':')),file=f,flush=True)


def grade(paths):
    for path in paths:
        out=Path(path).with_suffix('.grade')
        lines=Path(path).read_text().splitlines()
        check(len(lines)==33)
        with out.open('x') as f:
            for line in lines[1:]:
                row=json.loads(line)
                start=time.perf_counter_ns()
                raw=subprocess.check_output([sys.executable,'-m','lab.tread_verify'],
                                             input=json.dumps(row['payload']).encode())
                print(json.dumps(dict(scores=json.loads(raw),elapsed_ns=time.perf_counter_ns()-start,
                           job_digest=digest(row)),separators=(',',':')),file=f,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='grade':
        grade(sys.argv[2:])
    else:
        run(int(sys.argv[1]),sys.argv[2])
