"""Response-contingent D01 synthesis. No access to labels of future actions or goals."""
from itertools import combinations
import json
from collections import Counter
from lab.graph import Program

def check(v):
    if not v: raise ValueError('invalid candidate or tape')

def reply(p,w):
    v=p.run(list(w))[-1]
    check(type(v) is int and 0<=v<3)
    return v

def vote(entries,k=3):
    counts=[[0]*3 for _ in range(k)]
    for s,y in entries:
        check(0<=s<k and 0<=y<3)
        counts[s][y]+=1
    return [r.index(max(r)) for r in counts]

def fit(lock,rows):
    state=Program.load(lock)
    obj=json.loads(lock)
    labels=vote((reply(state,w),y) for w,y in rows)
    obj['nodes'].append(['gather',obj['out'],labels])
    obj['out']=len(obj['nodes'])-1
    return Program(obj)

def join(programs,mapping,cut=None):
    # Inline complete D01 programs; disjoint delayed cells.
    # The terminal code depends only on forecast values, never word IDs.
    nodes=[]
    init=[]
    keys=[]
    for i,p in enumerate(programs):
        offset=len(nodes)
        base=len(init)
        init.extend(p.initial)
        for op,*a in p.ops:
            if op in ('read','write'):a[0]+=base
            refs={'write':[1],'combine':[0,1],'compare':[0,1],'select':[0,1,2],
                  'gather':[0],'affine':[0],'repeat':[0]}.get(op,[])
            for j in refs:a[j]+=offset
            if op=='gather':a[1]=list(a[1])
            nodes.append([op,*a])
        keys.append(offset+p.out)
        if i==cut:
            keys[-1]=len(nodes)
            nodes.append(['constant',0])
    code=keys[0]
    for other in keys[1:]:
        nodes.append(['affine',code,3,0])
        nodes.append(['combine',len(nodes)-1,other])
        code=len(nodes)-1
    table=[0]*(3**len(keys))
    for values,s in mapping.items():
        addr=0
        for digit in values:addr=addr*3+digit
        table[addr]=s
    nodes.append(['gather',code,table])
    obj=dict(initial=init,nodes=nodes,out=len(nodes)-1)
    # Reserve room for the actual refit, which is the only new computation.
    Program(dict(initial=init,nodes=nodes+[['gather',obj['out'],[0,0,0]]],out=len(nodes)))
    return Program(obj).dump()

def partitions(n,limit=3):
    # Canonical set partitions. No preference from slot names.
    def visit(prefix,opened):
        if len(prefix)==n:
            yield tuple(prefix)
            return
        for s in range(min(limit,opened+1)):
            yield from visit(prefix+[s],max(opened,s+1))
    yield from visit([],0)

def project(signatures,assignment,fields):
    mapping={}
    for row,s in zip(signatures,assignment,strict=True):
        key=tuple(row[i] for i in fields)
        if mapping.setdefault(key,s)!=s:return None
    return mapping

def best(bank,rows,goals,later,cap,bill):
    words=[w for w,_ in rows]+list(goals)+list(later)
    nq=len(goals)
    m=len(rows)
    sig=[tuple(reply(p,w) for p in bank) for w in words]
    bill['program_steps']+=len(bank)*sum(map(len,words))
    types=sorted(set(sig))
    if len(types)>9:raise ValueError('support bound')
    position={s:i for i,s in enumerate(types)}
    index=[position[s] for s in sig]
    # All subsets of the behavior bank subject to the VM and head caps.
    usable=[]
    for n in range(1,len(bank)+1):
        for fields in combinations(range(len(bank)),n):
            sub=[bank[j] for j in fields]
            try:join(sub,{})
            except ValueError:
                bill['overflow']+=1
                continue
            usable.append(fields)
    if not usable:return None
    chosen=None
    for assignment in partitions(len(types),cap):
        bill['partitions']+=1
        for fields in usable:
            mapping=project(types,assignment,fields)
            if mapping is not None:break
        else:
            bill['unavailable']+=1
            continue
        bins=[assignment[i] for i in index]
        paid=list(zip(bins[:m],[y for _,y in rows]))
        now=vote(paid)
        hits=[0,0]
        for j in range(len(bank)):
            later_votes=[(bins[t],sig[t][j]) for t in range(m+nq,len(sig))]
            future=vote(paid+later_votes)
            for t in range(m,m+nq):
                hits[0]+=int(now[bins[t]]==sig[t][j])
                hits[1]+=int(future[bins[t]]==sig[t][j])
        key=(sum(hits),min(hits),-len(fields),-max(assignment))
        if chosen is None or key>chosen[0]:
            chosen=(key,hits,fields,mapping)
    key,hits,fields,mapping=chosen
    sub=[bank[j] for j in fields]
    lock=join(sub,mapping)
    return dict(lock=lock,fields=fields,mapping=list(mapping.items()),hits=hits,
                states=1-key[-1],signatures=len(types),
                necessary=len(set(sig[m:m+nq])),models=len(bank))

def plan(programs,rows,goals,later,offers,fee,cap=3):
    # Every offer is an input. None means no charge and no new label.
    # Equal prior per distinct observable function on supplied inputs.
    check(0<=fee<=1 and 1<=cap<=3 and len(goals)>0 and len(rows)>0)
    bill=Counter()
    words=[w for w,y in rows]+list(goals)+list(later)+list(offers)
    bank=[]
    classes=set()
    for p in programs:
        sign=tuple(reply(p,w) for w in words)
        bill['program_steps']+=sum(map(len,words))
        if any(sign[i]!=y for i,(w,y) in enumerate(rows)):
            bill['contradictions']+=1
            continue
        if sign not in classes:
            bank.append(p)
            classes.add(sign)
        else:bill['duplicates']+=1
    check(1<=len(bank)<=6)
    options=[]
    for w in [None,*offers]:
        groups={}
        for j,p in enumerate(bank):
            v=None if w is None else reply(p,w)
            if w is not None:bill['program_steps']+=len(w)
            groups.setdefault(v,[]).append(j)
        branches=[]
        for y,indices in groups.items():
            r=list(rows) if w is None else list(rows)+[(w,y)]
            branch=best([bank[j] for j in indices],r,goals,later,cap,bill)
            if branch is None:break
            branches.append(dict(y=y,indices=indices,**branch))
        if len(branches)!=len(groups):
            options.append(dict(w=w,rejected=True))
            continue
        score=sum(sum(b['hits']) for b in branches)/(2*len(goals)*len(bank))
        options.append(dict(w=w,branches=branches,score=score,net=score-fee*(w is not None)))
    valid=[i for i in range(len(options)) if 'net' in options[i]]
    if not valid:raise ValueError('all alternatives exceed D01 cap')
    return dict(options=options,choice=max(valid,key=lambda i:options[i]['net']),bill=dict(bill))

def execute(plan,rows,emit,buy):
    # Commit the entire transaction before the callback and isolate its inputs.
    frozen=json.dumps(plan,sort_keys=True)
    copy=json.loads(frozen)
    action=copy['options'][copy['choice']]
    tape=[(list(w),y) for w,y in rows]
    emit(frozen)
    y=None
    if action['w'] is not None:
        y=buy(action['w'][:])
        check(type(y) is int and 0<=y<3)
        tape.append((action['w'],y))
    for b in action['branches']:
        if b['y']==y:return b,tape,fit(b['lock'],tape)
    return None,tape,None
