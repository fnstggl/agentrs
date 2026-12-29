"""Actively distinguish executable proposals. No access to host state."""
import numpy as np
from collections import Counter,deque
from random import Random
from time import process_time_ns
from .witness import solve,table
from .retain import build,replay,features
from .policy import STOP,investigate
from .agent import port
from .graph import check
from .run import digest


def model(g,observed):
    cnt=[[0]*4 for _ in g]
    visits=Counter()
    for w,y in observed:
        s=0
        cnt[0][y[0]]+=1
        prev=-1
        for a,v in zip(w,y[1:]):
            edge=s*4+a
            visits[edge]+=1
            visits[prev,edge]+=1
            prev=edge
            s=g[s][a]
            cnt[s][v]+=1
    return (g,[x.index(max(x)) for x in cnt]),visits


def predict(m,w):
    t,l=m
    s=0
    z=[l[0]]
    for a in w:
        s=t[s][a]
        z.append(l[s])
    return tuple(z)


def distinguish(x,y,bill,horizon=6):
    """Shortest distinguishing word via a search on pairs of internal states."""
    queue=deque([(0,0,())])
    seen={(0,0)}
    while queue:
        i,j,w=queue.popleft()
        if len(w)>=horizon:
            continue
        for a,(u,v) in enumerate(zip(x[0][i],y[0][j])):
            bill['pair_edges']+=1
            if x[1][u]!=y[1][v]:
                return w+(a,)
            if (u,v) not in seen:
                seen.add((u,v))
                queue.append((u,v,w+(a,)))
    return None


def explain(base,data,bill):
    g,bank,stats=solve(base,data)
    bill.update(stats)
    bill['searches']+=1
    m,c=model(g,data)
    hyps=[m]
    used={tuple(sum(g,[]))}
    for t,_ in bank:
        if t not in used:
            used.add(t)
            hyps.append(model(table(t),data)[0])
    bill['hypotheses']+=len(hyps)
    return hyps,c


def offers(hyps,c,blocked,seed,bill,random_only=False):
    rng=Random(seed)
    generated=[]
    for h in hyps[1:]:
        path=distinguish(hyps[0],h,bill)
        if path is None:
            continue
        w=path+tuple(rng.randrange(4) for _ in range(6-len(path)))
        if w not in blocked and w not in generated:
            generated.append(w)
        if len(generated)==12:
            break
    chance=[]
    rng=Random(7261*seed+14)
    while len(chance)<24:
        w=tuple(rng.randrange(4) for _ in range(6))
        if w not in blocked and w not in chance:
            chance.append(w)
    options=chance if random_only else (generated+[w for w in chance if w not in generated])[:24]
    rows=[]
    for w in options:
        preds=[predict(h,w) for h in hyps]
        counts=Counter(preds)
        endings=Counter(p[-1] for p in preds)
        n=len(preds)
        p=1-sum((q/n)**2 for q in counts.values())
        q=1-sum((v/n)**2 for v in endings.values())
        s=0
        prev=-1
        edges=pairs=0.
        seen=set()
        for a in w:
            e=4*s+a
            if e not in seen:
                edges+=1/(1+c[e])
            if (prev,e) not in seen:
                pairs+=1/(1+c[prev,e])
            seen.update([e,(prev,e)])
            s=hyps[0][0][s][a]
            prev=e
        rows.append([1.,p,q,edges/6,pairs/6,float(len(counts)>1),1/n])
    bill.update(forecasts=len(hyps)*24,probe_steps=len(hyps)*24*6)
    return options,np.array(rows),0 if random_only else len(generated)


class Price:
    def __init__(self,weights):
        self.w=np.asarray(weights)
    def value(self,x):
        return float(self.w@x)


def teach(practice):
    """Supervise one-step value with real validation consequences on practice only."""
    examples=[]
    bill=Counter()
    start=process_time_ns()
    for i,(base,data,ask,questions) in enumerate(practice):
        hold=[(w,ask(w)[-1]) for w in questions]
        bill.update(devices=1,validation=len(hold),prefix=len(data))
        def quality(m):
            bill['validation_forecasts']+=len(hold)
            return sum(predict(m,w)[-1]==y for w,y in hold)/len(hold)
        for n in (1,2,4,8):
            d=data[:n]
            group,visits=explain(base,d,bill)
            current=quality(group[0])
            choices,x,_=offers(group,visits,set(),4001*i+n,bill)
            for j in (0,1,2,12,13,14):
                w=choices[j]
                updated,_=explain(base,d+[(w,ask(w))],bill)
                examples.append((x[j],quality(updated[0])-current))
                bill['trials']+=1
    x,y=map(np.asarray,zip(*examples))
    w=np.linalg.solve(x.T@x+.1*np.eye(x.shape[1]),x.T@y)
    bill.update(cpu_ns=process_time_ns()-start,positive=int((y>0).sum()),negative=int((y<0).sum()))
    return dict(weights=w.tolist(),cost=dict(bill))


def session(base,initial,ask,seed,weights,mode):
    """Reply channel ends at the transcript. Blind buyer sees only the initial 8."""
    start=process_time_ns()
    bill=Counter()
    data=list(initial)
    log=[]
    stopped=False
    used=set()
    buyer=Price(weights)
    if mode in ('fixed','pool'):
        buyer=Price([0,1,0,0,.01,0,0])
    if mode=='cover':
        buyer=Price([0,0,0,0,1,0,0])
    for turn in range(8):
        if turn%2==0:
            current=explain(base,data,bill)
            if not turn:
                frozen=current
                first=current[0][0][0]
        hypotheses,c=frozen if mode=='blind' else current
        menu,x,made=offers(hypotheses,c,used,seed*100+turn,bill,mode in ('pool','chance'))
        v=port(menu,1)
        scores=investigate(buyer,x,v,features)
        a=max(scores,key=lambda a:(scores[a],a==STOP))
        if mode=='chance':
            a=(2,(0,))
        stopped=stopped or a==STOP
        # The host supplies a paid passive word when the policy stops.
        if stopped:
            w=offers([frozen[0][0]],frozen[1],used,seed*100+turn,bill,True)[0][0]
            j=-1
        else:
            j=a[1][0]
            w=menu[j]
        predictions=[predict(h,w) for h in hypotheses]
        event=dict(w=w,j=j,generated=made,top=max(scores.values()),votes=len(set(predictions)),
                   forecast=predictions[0],other=next((v for v in predictions if v!=predictions[0]),None),
                   receipt=digest([data,menu,list(scores.values()),predictions]))
        log.append(event)
        reply=ask(w)
        used.add(w)
        bill.update(active=int(not stopped),passive=int(stopped),letters=len(w),fee=1)
        data.append((w,reply))
    g,_,stats=solve(base,data)
    bill.update(stats)
    bill.update(searches=1,cpu_ns=process_time_ns()-start)
    tokens=build(base,g)
    check(replay(base,tokens)==g)
    return dict(graph=g,initial=first,events=log,edits=tokens,bill=dict(bill)),data
