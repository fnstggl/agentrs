"""Counterexample-driven state refinement. No target, environment or grade imports."""
from collections import Counter,deque
from random import Random
from time import process_time_ns
from .stream_synth import (initial, complete, compile_roles, price, branch, step,
                           light, FREE, fit, distinguish, walk)
from .stream_probe import key, predict
from .run import digest


def synthesize(b,root,data,slots,work,cap=40000,keep=160):
    """Lazy finite program search. Resolve conflicts against ALL traces before
    growing at the next open transition. Roll back a merge, including one made
    several words ago. The same instruction may execute in many caller frames.
    """
    n=len(b)
    stack=[root]
    found=[]
    start=work['scans']
    words=sorted(data,key=lambda r:-len(set(zip(r[0],r[1],r[1][1:]))))
    while stack and work['scans']-start<cap and len(found)<keep:
        h=stack.pop()
        work['scans']+=1
        conflicts=False
        unknown=None
        for w,l in words:
            s=p=0
            for a,v in zip(w,l[1:]):
                work['visits']+=1
                u,q=step(n,h,s,p,a)
                if u==FREE:
                    if unknown is None:
                        unknown=(s,p,a,v)
                    break
                if light(h[1],u,q)!=v:
                    conflicts=True
                    break
                s,p=u,q
            if conflicts:
                break
        if conflicts:
            work['refuted']+=1
            continue
        if unknown is None:
            found.append(h)
            work['consistent']+=1
            continue
        variants=[]
        for x,_,_ in branch(n,h,*unknown,work):
            if len(x[0])>n+slots:
                work['outside']+=1
            else:
                variants.append(x)
        # Earlier bindings can be overturned without outvoting newer evidence.
        stack.extend(reversed(sorted(variants,key=lambda x:price(b,x))))
    work['unsearched']+=len(stack)
    return found


def code(b,h):
    # Count distinct instructions shared across callers. A relative destination
    # and a repeated absolute destination are equally cheap. Prefer an unaltered
    # ordinary edge to a redirect, and a short repeated transition over exceptions.
    t,y=complete(b,h)
    n=len(b)
    edits=[(a,u) for i,row in enumerate(t[:n]) for a,u in enumerate(row) if u!=b[i][a]]
    return (len(t)-n)*6+len(edits)+len(set(edits))*3+sum(
            2*(len(set(r))-1)+4-max(Counter(r).values()) for r in t[n:])


def solve(b,h,rows,work,challenge=True):
    # In the same language as stream_synth. Never consult a minimum target size.
    matches=[]
    first=None
    for count in range(6):
        candidates=synthesize(b,h,rows,count,work)
        if candidates and first is None:
            first=count
        matches.extend(candidates)
        if first is not None and (not challenge or count>=first+1):
            break
    if not matches:
        work['failed']+=1
        matches=[h]
    seen=set()
    out=[]
    def add(model,description):
        sig=key(*model)
        work['compiled']+=1
        if sig not in seen:
            out.append((model,description))
            seen.add(sig)
        else:
            work['duplicates']+=1
    ordered=sorted(set(matches),key=lambda z:(code(b,z),z))
    for m in ordered:
        add(compile_roles(len(b),complete(b,m)),code(b,m))
    if challenge:
        # Unexamined edges are hypotheses, not permission to fill every blank
        # with the modal destination. Predict explicit counterfactuals.
        for t,y in ordered[:4]:
            for i,row in enumerate(t):
                for a,v in enumerate(row):
                    if v!=FREE:
                        continue
                    for d in range(-int(i>=len(b)),len(t)):
                        op=complete(b,(t,y),(i,a,d))
                        add(compile_roles(len(b),op),code(b,op))
    return out


def witnesses(primary,rivals,rows,work):
    """Find u,v with identical current state. A recorded continuation after u
    is the control. Ask for it after v if a rival predicts a different lamp."""
    anchors={}
    for w,y in rows:
        for j,s in enumerate(walk(primary[0],w)):
            for end in range(j+1,len(w)+1):
                anchors.setdefault(s,{}).setdefault(tuple(w[j:end]),(tuple(w[:j]),y[end]))
    result={}
    for other in rivals:
        todo=deque([(0,0,())])
        seen={(0,0)}
        found=False
        while todo and not found:
            a,c,v=todo.popleft()
            for t,(u,lamp) in anchors.get(a,{}).items():
                if u==v or len(v)+len(t)>10:
                    continue
                p=c
                for symbol in t:
                    work['witness_steps']+=1
                    p=other[0][p][symbol]
                if other[1][p]!=lamp:
                    result.setdefault(v+t,(u,v,t,lamp,other[1][p]))
                    found=True
                    break
            if len(v)<9:
                for letter,pair in enumerate(zip(primary[0][a],other[0][c])):
                    if pair not in seen:
                        seen.add(pair)
                        todo.append((*pair,v+(letter,)))
    return result


def query(panel,data,rng,work,paired=True):
    models=[q for q,d in panel]
    if len(models)>48:
        models=models[:24]+rng.sample(models[24:],24)
    anchors=witnesses(models[0],models[1:],data,work) if paired else {}
    options={}
    for word,proof in anchors.items():
        options[word+tuple(rng.choices(range(4),k=10-len(word)))]=proof
    for m in models[1:]:
        w=distinguish(models[0],m,work)
        if w:
            options.setdefault(w+tuple(rng.choices(range(4),k=10-len(w))),None)
    while len(options)<48:
        options.setdefault(tuple(rng.choices(range(4),k=10)),None)
    def forecast(w):
        work['forecast_steps']+=len(models)*10
        return [predict(m,w) for m in models]
    def score(w):
        pred=forecast(w)
        # Probability of separating two different behaviors, with a premium
        # for experimentally testing an existing state identification.
        n=len(pred)
        split=1-sum(a*a for a in Counter(pred).values())/(n*n)
        return split+.12*(options[w] is not None),len(set(w))
    w=max(options,key=score)
    return w,dict(aliases=options[w],forecasts=forecast(w),programs=len(panel),
                  pool=digest(models),candidates=digest(list(options)),prior=digest(data))


def infer(base,data):
    work=Counter()
    b,h=initial(base,data[:8])
    g=solve(b,h,data[8:],work,False)[0][0][0]
    return g,dict(work)


def run(base,prefix,ask,seed,mode='active'):
    start=process_time_ns()
    work=Counter()
    data=list(prefix)
    b,h=initial(base,prefix)
    events=[]
    for j in range(8):
        rng=Random(f'c/{seed}/{j}')
        panel=solve(b,h,data[8:],work)
        w,e=query(panel,data,rng,work,mode!='split_only')
        if mode=='random':
            w=tuple(rng.choices(range(4),k=10))
            e=dict(forecasts=[predict(m,w) for m,_ in panel[:48]],aliases=None,prior=digest(data))
        events.append(e)
        y=ask(w)
        if e['aliases']:
            u,v,t,lamp,_=e['aliases']
            e['refuted']=y[len(v)+len(t)]!=lamp
        data.append((w,y))
    g=solve(b,h,data[8:],work,False)[0][0][0]
    work['cpu_ns']=process_time_ns()-start
    return g,data,events,dict(work)
