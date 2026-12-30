"""One live caller. Forecast, acquire, prune, fix graph and refit."""
from .bindings import *
from .host import KINDS,prior,samples,goals,service,draw
from .induction import erase
from .diagnostic_test import donors
from .preflight import fast,monoid
from lab.merge_transducer import learn
from suffix_lab.grade import grade
from suffix_lab.algebra import sham
from hashlib import sha256
from copy import deepcopy
import json,sys,resource

def digest(obj):
    return sha256(json.dumps(obj,separators=(',',':')).encode()).hexdigest()

def choose(models,live,options,bill):
    # The raw reply vectors are committed before ask(). Observe no target
    # output while selecting the most balanced predicted split.
    if len(live)<2:return None,dict(reason='insufficient rivals')
    selected=sorted(live,key=lambda t:(-t[2],t[0],t[1]))[:128]
    size=sum(x[2] for x in selected)
    n=len(options)
    weights=[Counter() for _ in options]
    for c in selected:
        g=table(models,c)
        for i,w in enumerate(options):
            y=tuple(predict(g,w))
            weights[i][y]+=c[2]
            bill['forecasts']+=len(w)
    scores=[size**2-sum(v*v for v in q.values()) for q in weights]
    j=max(range(n),key=lambda i:scores[i])
    if not scores[j]:return None,dict(reason='agreement on offers',pool=digest(selected))
    return options[j],dict(reason='split',mass=size,value=scores[j],pool=digest(selected),
                            forecasts=sorted(weights[j].items()),offers=digest(options))

def stage(models,prefix,old):
    t=clock()
    live,bill=bank(models,prefix,old)
    return live,bill,clock()-t

def interact(models,prefix,pool,b,old,tape,ask,seed,active):
    start=clock()
    live=pool[:];bill=b.copy();rows=list(prefix)
    events=[]
    for t in range(12,16):
        w=None
        if active:
            offers=draw(seed,f'offer/{t}',32,12,list(range(6)))
            allowed=[w for w in offers if w not in tape and w not in [u for u,_ in rows]]
            w,log=choose(models,live,allowed,bill)
        else:log=dict(reason='random')
        if w is None:w=tape[t]
        log.update(before=digest(rows),count=len(live),word=w)
        log['commit']=digest(log)
        y=ask(w)
        rows.append((w,y))
        live=prune(models,live,[(w,y)],bill)
        log.update(y=y,after=len(live))
        events.append(log)
    merge,c=learn(rows,6)
    g,win=pick(models,live,rows,old,merge)
    return rows,live,dict(graph=g,events=events,win=win,bill=bill,merge=c,elapsed=clock()-start)

def query_model(models,d,old,merge,depth=4):
    pool,cost,ns=stage(models,d,old) if depth==4 else (None,None,None)
    if depth!=4:
        t=clock()
        pool,cost=bank(models,d,old,depth)
        ns=clock()-t
    g,k=pick(models,pool,d,old,merge)
    return g,dict(win=k,bill=cost,elapsed=ns,support=digest(pool))

def case(seed,kind,models,cuts,schemas):
    first=clock()
    tape=samples(seed)
    old=prior(seed)
    f=service(seed,kind)
    start=[(w,f(w)) for w in tape[:12]]
    pool,b,ns=stage(models,start,old)
    common=dict(ns=ns,bill=b,initial=digest(pool))
    data,live,story=interact(models,start,pool,b,old,tape,f,seed,True)
    other,blind,random=interact(models,start,pool,b,old,tape,f,seed,False)
    assert len(set(w for w,y in data))==16
    original=story['graph']
    longer=data+[(w,f(w)) for w in tape[16:]]
    plain=other+longer[16:]
    banks={};details={}
    for cap in (16,32):
        d=longer[:cap]
        t=clock()
        merge,work=learn(d,6)
        c=dict(merge=work,merge_ns=clock()-t)
        G=dict(held=original,merge=merge,random=random['graph'],old=old,sham=sham(original))
        rev=d[:8]+list(reversed(d[8:]))
        G['cold'],c['cold']=query_model(models,rev,old,merge)
        t=clock()
        more=prune(models,live,d[16:],b)
        G['revised'],c['selected']=pick(models,more,d,old,merge)
        c['additional_ns']=clock()-t
        assert digest(more)==c['cold']['support']
        assert G['revised']==G['cold']
        G['cut'],c['cut']=query_model(cuts,d,old,merge)
        G['cut_lock']=G['cut'] if cap==16 else banks[16]['cut']
        # Recover the exact learned objects, without new donor acquisition.
        G['restore'],c['restore']=query_model(deepcopy(models),data,old,learn(data,6)[0])
        assert G['held']==G['restore']
        wrong=[models[int(kind=='csv')]]
        G['other'],c['other']=query_model(wrong,d,old,merge)
        G['single'],c['single']=query_model(models,d,old,merge,1)
        ref,c['library']=fast(d,old,schemas)
        G['library']=ref or merge
        banks[cap]=G;details[cap]=c
    acquired=clock()-first
    W=goals(seed)
    truth=[f(w) for w in W]
    fits={}
    for cap,G in banks.items():
        z=grade({k:g for k,g in G.items() if k!='random'},longer[:cap],W,truth)
        z.update(grade({'random':G['random']},plain[:cap],W,truth))
        assert z['held']==z['restore']
        assert z['held']['bits_right']==z['sham']['bits_right']
        fits[cap]=z
    assert fits[16]['held']['sha']==fits[32]['held']['sha']
    return dict(seed=seed,kind=kind,paid=longer,initial=common,story=story,passive=random,
                banks=banks,history=details,grades=fits,search_ns=acquired,
                total_ns=clock()-first,peak_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    start=clock()
    models=[catalog(m) for m in donors()]
    cuts=[catalog(erase(m)) for m in donors()]
    schemas={k:monoid(k) for k in KINDS[:2]}
    print(json.dumps(dict(setup_ns=clock()-start)),flush=True)
    for i in range(210,218):
        for k in KINDS:
            print(json.dumps(case(i,k,models,cuts,schemas),separators=(',',':')),flush=True)
