"""Prior-drawn disposable synthetic exercises. No installation data or feedback."""
import json,resource,time,hashlib
import numpy as np
if __package__:
    from . import hub
else:
    import hub


def matrix(spec,words):
    mode,p,f,c=spec
    keys=np.array([0]+(p if mode else list(range(1,13))))
    f=np.array([0]+(f or [0]*12))
    c=np.array([0]+(c or [0]*12))
    frame=np.broadcast_to(np.eye(3,dtype=int),(len(words),3,3)).copy()
    switch=np.zeros(len(words),int)
    result=[]
    for token in np.asarray(words).T:
        k,code=divmod(token,9)
        update=hub.CAT[keys[k]]
        if mode in (0,1):
            frame[k!=0]=update[k!=0]
        else:
            turn=np.where((switch!=f[k])[:,None,None],update@frame,frame@update)
            frame=turn
        switch^=c[k]
        result.append(frame[np.arange(len(k)),code//3,code%3])
    return np.array(result).T


def same(s,t):
    def code(s):
        m,p,f,c=s
        if m==0:
            p=list(range(1,13))
        if not p or not any(p):
            return 'constant'
        if m<2:
            return 'replacement',p
        exposed=hub.NEG[np.ix_(p,p)].any(1)
        bits=[x if ok else 0 for x,ok in zip(f,exposed)]
        return 'dynamic',p,bits,(c or [0]*12) if exposed.any() else []
    return code(s)==code(t)


def fixture(h):
    r=np.random.default_rng([82773194,h])
    p=r.integers(24,size=12).tolist()
    f=r.integers(2,size=12).tolist()
    c=r.integers(2,size=12).tolist()
    a=r.uniform(.9,1.1)*r.choice([-1,1])
    b=r.uniform(-.3,.3)
    return p,f,c,a,b,r.normal(0,.32,(32,8)),[r.integers(117,size=(64,n)) for n in (12,16)]


def trial(law,h):
    p,f,c,a,b,noise,fresh=fixture(h)
    m=max(0,law-1)
    truth=[m,p if m else [],f if m>1 else [],c if m>2 else []]
    if not m:
        a,b=1.-2*law,0.
    t=time.process_time()
    asked=[]
    def ask(w):
        assert len(w)==8 and all(type(v) is int and 0<=v<117 for v in w)
        y=a*matrix(truth,[w])[0]+b+noise[len(asked)]
        asked.append([w.copy(),y.tolist()])
        return y.tolist()
    bought=hub.buyer(ask)
    dt=time.process_time()-t
    x,y=bought['x'],bought['y']
    assert len(asked)==len(bought['events'])==len(x)==len(y)==32
    assert asked==list(map(list,zip(x,y)))
    assert all(len(u['forecast'])==8 and np.isfinite(u['forecast']).all() for u in bought['events'])
    track=[k-1 for k in bought['work']['roots']]
    misses=hub.commission(y)[2][1:]!=np.array(truth[1] or list(range(1,13)))
    row=dict(law=law,h=h,missed=int(misses.sum()),roots=int(misses[track].sum()),
             order_sha=hashlib.sha256(json.dumps(bought,sort_keys=True).encode()).hexdigest())
    def q(spec,n):
        z=matrix(spec,x[:n]).ravel()
        slope,intercept=np.linalg.lstsq(np.column_stack([z,np.ones(len(z))]),np.ravel(y[:n]),rcond=None)[0]
        answer=np.concatenate([(slope*matrix(spec,w)+intercept-a*matrix(truth,w)-b).ravel() for w in fresh])
        return float(np.maximum(0,1-np.abs(answer)/2).mean())
    cpu=[]
    for n in (16,32):
        tic=time.process_time()
        spec,log=hub.solve(x[:n],y[:n])
        cpu.append(time.process_time()-tic)
        assert spec is not None
        json.dumps([spec,log])
        exact=same(spec,truth)
        row[str(n)]=dict(exact=exact,q=q(spec,n),mode=spec[0],loss=log['passes'][-1]['loss'])
        if n==16:
            row['frozen']=q(spec,32)
        if not exact and n==32:
            row['wrong']=[truth,spec]
    return row,dt,max(cpu)


def run(n=32):
    start=time.process_time()
    data={}
    draws=[]
    purchase=[]
    fit=[]
    for law,name in enumerate(('Still','Code','Bind','Frame','Clutch')):
        rows=[]
        for h in range(n if law>=2 else 4):
            r,t,b=trial(law,h)
            purchase.append(t)
            fit.append(b)
            rows.append(r)
            draws.append(r)
        def report(cap):
            q=[record[cap]['q'] for record in rows]
            return dict(equal=sum(record[cap]['exact'] for record in rows),mean=float(np.mean(q)),
                        minimum=min(q),solved=sum(z>=.90 for z in q))
        data[name]=dict(rows=len(rows),missed=sum(r['missed'] for r in rows),bad_root=sum(r['roots'] for r in rows),
                        early=report('16'),frozen=float(np.mean([r['frozen'] for r in rows])),cold=report('32'),
                        failed_exact=[r['h'] for r in rows if not r['32']['exact']])
    return dict(cases=data,peak_buy=max(purchase),peak_fit=max(fit),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                seconds=time.process_time()-start,
                digest=hashlib.sha256(json.dumps(draws,sort_keys=True).encode()).hexdigest())


if __name__=='__main__':
    print(json.dumps(run(),indent=1,sort_keys=True))
