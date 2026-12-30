from synth import *

def readout(g,x,y):
    p=eval_many(g,x)
    yr=np.array(y,dtype=np.int16)*2-1
    return np.stack([(1-p).astype(np.int16)@yr>0,p.astype(np.int16)@yr>0],1).astype(np.uint8)

def heads(z,h):
    return h[np.arange(len(h))[:,None],z]

def options(e,seed,number=48):
    """Generate by changing an observed coordinate or solving one proposed equation."""
    rng=Random(seed)
    out={}
    bill=Counter()
    for i in range(20*number):
        if len(out)==number:break
        x=list(rng.choice(e.x)) if i%3!=1 else [rng.randint(1,8) for _ in range(6)]
        tags=[0,0,0]
        kind=i%4
        if kind<2:
            j=rng.randrange(6)
            x[j]=rng.randint(1,8)
        if kind>0 and e.parents:
            # Offset a change by solving for any variable in a live equation.
            a=rng.choice(e.parents)
            j=rng.choice([v for v in range(6) if a[v]])
            x[j]-=a[j]*sum(b*c for b,c in zip(a,x+[1]))
            tags[0]=1
        if min(x)<1 or max(x)>8:
            bill['invalid']+=1
        elif tuple(x) in e.x or tuple(x) in out:
            bill['duplicate']+=1
        else:out[tuple(x)]=tags[0]
    bill['offered']+=len(out)
    return list(out),bill

def information(e,gs,score,opts):
    pre=eval_many(gs,opts)
    h=readout(gs,e.x,e.y)
    # Exploratory rivals keep their own proposed orientation when
    # one output value was never seen, not the deployment fallback.
    constant=h[:,0]==h[:,1]
    h[constant]=[0,1]
    p=heads(pre,h)
    w=np.exp(8*(score-score.max()))
    w/=w.sum()
    freq=w@p
    prob=p.mean(0)
    xx=np.array(opts)
    shifts=np.count_nonzero(xx[:,None,:]!=np.array(e.x)[None,:,:],axis=-1)
    target=np.array(e.y)
    near=np.where(target,shifts,7).min(1)/6
    far=np.where(1-target,shifts,7).min(1)/6
    tests=matrix(e.parents,opts)
    phi=np.stack([freq,prob,freq*(1-freq),prob*(1-prob),p[0],1-near,1-far,
                  (xx==1).mean(1),np.array([len(set(r)) for r in opts])/6,
                  tests.mean(0),np.abs(freq-prob),shifts.min(1)==1,
                  (1-near)*prob,(1-far)*prob,prob*(1-prob)*(1-near),
                  freq*(1-freq)*(1-far)],1)
    return p,phi

def proposal(e,beam,seed,style,w):
    gs,_,score=beam
    opts,bill=options(e,seed)
    p,f=information(e,gs,score,opts)
    gain=f@w
    if style=='random':j=Random(seed).randrange(len(opts))
    elif style=='entropy':j=int(f[:,3].argmax())
    elif style=='passive':j=0
    else:j=int(gain.argmax())
    i=next((k for k in range(1,len(p)) if p[k,j]!=p[0,j]),1)
    e.bill.update(bill)
    e.bill.update(hypothesis_offers=p.size)
    return dict(x=opts[j],two=[gs[0],gs[i]],bits=[int(p[0,j]),int(p[i,j])],
                count=len(opts),choice=j,gain=float(gain[j]),bill=dict(bill))
