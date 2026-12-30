"""Joint intervention design for equality-equivariant copy graphs only."""
from collections import Counter
from copygraph import compile_copy,conjure,predict,stimuli,induce
from extend import learn
from lab.policy import STOP,investigate,Margins
from lab.schema import View,Goal
import json

def valid(q):
    if not q:raise ValueError("invalid transaction")

def remap(y,tags):
    return [tags[s-1] if s else 0 for s in y]

def abstract(w,tags,reply):
    raw,colors=reply
    valid(0<len(w)<=24 and len(w)==len(tags)==len(raw)==len(colors))
    valid(len(set(tags))==len(tags) and all(type(t)==int and 1<=t<=24 for t in tags))
    valid(all(type(t)==int and 0<=t<4 for t in colors))
    inv={t:i+1 for i,t in enumerate(tags)}
    inv[0]=0
    valid(all(type(t)==int and t in inv and inv[t]<=j+1 for j,t in enumerate(raw)))
    return list(w),[inv[t] for t in raw]

def unpack(tape):
    rows=[]
    seen={}
    for w,t,(r,c) in tape:
        rows.append(abstract(w,t,(r,c)))
        for x,y in zip(r,c):valid(seen.setdefault(x,y)==y)
    return rows,seen

def allocate(w,pred,seen,neutral=False):
    valid(len(pred)>0 and 0<len(w)<=24)
    guaranteed=set.intersection(*(set(y) for y in pred))-{0}
    rank=sorted(range(1,len(w)+1),key=lambda j:(j not in guaranteed,-sum(j in y for y in pred),j))
    palette=sorted(range(1,25),key=lambda z:(z in seen,z))
    assignment=dict(zip(rank,palette))
    tags=[assignment[j] for j in range(1,len(w)+1)]
    if neutral:tags=list(range(1,len(w)+1))
    forecasts=[remap(y,tags) for y in pred]
    target=set.intersection(*(set(y) for y in forecasts))-set(seen)-{0}
    if not neutral:valid(len(target)==min(len(guaranteed),len(set(range(1,25))-set(seen))))
    return dict(w=list(w),tags=tags,forecasts=forecasts,protect=sorted(target))

def lock(tape):
    rows,seen=unpack(tape)
    g,rule,rejections=learn(rows)
    valid(len(g['table'][0])<=32 and all(predict(g,w)==y for w,y in rows))
    return g

def cold(g,tape):
    raw=compile_copy(g,list(range(25)))
    counts=[Counter() for _ in range(25)]
    for w,tags,reply in tape:
        abstract(w,tags,reply)
        x=[a*25+t for a,t in zip(w,tags)]
        for v,c in zip(raw.run(x),reply[1],strict=True):counts[v][c]+=1
    return compile_copy(g,[max(range(4),key=c.__getitem__) for c in counts])

def feature(d,blind=False):
    groups=len(set(map(tuple,d['forecasts'])))
    covers=len(d['protect'])
    return (('bias',),('n',len(d['w'])//6),('seen',covers),('split',0 if blind else groups),
            ('joint',covers,0 if blind else groups))

def options(tape,neutral=False):
    rows,seen=unpack(tape)
    bank=conjure(rows)
    if not bank:bank=[induce(rows)[0]]
    offers=set(stimuli(rows))
    # Calibration can be requested even when geometry looks resolved.
    for a in range(3):offers.add((a,)*24)
    return bank,[allocate(w,[predict(g,w) for g in bank],seen,neutral) for w in sorted(offers)]

def step(tape,est,emit,ask,mode='learned',price=10,neutral=False):
    valid(mode in ('learned','blind','cover') and 8<=len(tape)<16)
    bank,offers=options(tape,neutral)
    choices=tuple((2,(i,)) for i in range(len(offers)))+(STOP,)
    v=View(tuple((i,tuple(d['w'])) for i,d in enumerate(offers)),Goal(0,0),choices,
           (price,)*len(offers)+(0,),16-len(tape))
    scores=investigate(est,offers,v,lambda ds,v,a:feature(ds[a[1][0]],mode=='blind'))
    if mode=='cover':
        scores={a:(len(d['protect'])/24-price/1000) for a,d in zip(choices,offers)}
        scores[STOP]=0.
    a=max(scores,key=lambda a:(scores[a],a==STOP))
    d=None if a==STOP else offers[a[1][0]]
    emit(json.dumps(dict(bank=bank,offer=d,logits=list(scores.values()),checked=len(offers),mode=mode,price=price)))
    if d is None:return list(tape),False
    reply=ask(d['w'][:],d['tags'][:])
    result=list(tape)+[(d['w'],d['tags'],reply)]
    unpack(result)
    return result,True
