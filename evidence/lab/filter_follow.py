"""Second and final development panel for file selection."""
from fnmatch import fnmatchcase
from random import Random
import time,resource,json,sys
import numpy as np
from .filter_editor import change
from .filter_buyer import setup,opening,sequence,training
from .filter_panel import cold
from .filter_host import charset,device,CHARS,KINDS
from .filter_memory import compact,core,fit,compile_rule,freeze_bytes,opportunities,challenge
from .contrast_panel import run
from .graph import check,Program

ALL=KINDS+('double','separate')

def world(h,j,k):
    seed=h*101+j
    groups=charset(h)
    if k in KINDS:
        return device(groups,seed,k)
    r=Random(seed)
    base=tuple(r.randrange(8) for _ in range(7))
    a=list(range(7))
    r.shuffle(a)
    allowed=[list(range(8)) for _ in base]
    allowed[a[0]]=[base[a[0]]]
    for i in a[1:3]:
        allowed[i]=list(next(g for g in groups if base[i] in g))
    for i in (a[1],a[1] if k=='double' else a[2]):
        allowed[i].append(r.choice([x for x in range(8) if x not in allowed[i]]))
    pat=''.join('?' if len(g)==8 else '['+''.join(CHARS[c] for c in g)+']' for g in allowed)+'.dat'
    def ask(w):
        return int(fnmatchcase(''.join(CHARS[c] for c in w)+'.dat',pat))
    def tests(n,exclude):
        rng=Random(98765431+seed*317)
        seen=set(exclude)
        pos,neg=[],[]
        for _ in range(100*n):
            w=tuple(rng.choice(g) for g in allowed)
            i=rng.choice(a[:3])
            v=w[:i]+(rng.choice([x for x in range(8) if x not in allowed[i]]),)+w[i+1:]
            if w not in seen and v not in seen:
                pos.append(w)
                neg.append(v)
                seen.update((w,v))
                if len(pos)==n:
                    return pos+neg
        raise ValueError('test capacity')
    return base,ask,tests

def expand(g,base,group):
    return [tuple(i for i in range(8) if v==0 or i==c or (v==1 and group[c,i])) for c,v in zip(base,g)]

def simple(rule,head):
    # Generic fixed position-wise comparator. Store every violation ID.
    # At the end require each to equal 0 or one fitted ID.
    y,a,b=head
    nodes=[]
    def op(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x,t=op('input'),op('read',0)
    z,o=op('constant',0),op('constant',1)
    v=op('gather',op('combine',op('affine',t,8,0),x),
         [8*i+c+1 if c not in row else 0 for i,row in enumerate(rule) for c in range(8)]+[0]*8)
    op('write',0,op('combine',t,o))
    ids=[]
    for i in range(7):
        u=op('read',i+1)
        ids.append(u)
        op('write',i+1,op('select',op('compare',t,op('constant',i)),v,u))
    p,q=op('constant',a),op('constant',b)
    yes,no=op('constant',y),op('constant',1-y)
    val=yes
    for u in ids:
        val=op('select',op('compare',u,z),val,op('select',op('compare',u,p),val,
                   op('select',op('compare',u,q),val,no)))
    return Program(dict(initial=[0]*8,nodes=nodes,out=val))

def play(h,j,k,model):
    base,ask,tests=world(h,j,k)
    group=np.array(model['group'],bool)
    prior=np.array(model['prior'])
    b=setup(h*101+j+9133267,base,group,prior)
    opening(b,ask)
    trace=sequence(b,ask,model,'split')
    g=b.G[b.choose()]
    rule=expand(g,base,group)
    r=list(zip([b.words[i] for i in b.used],b.answers))
    slots=opportunities(rule,r)[:4]
    extra=b.words[8:]
    planned=challenge(base,rule,r,extra)
    old=set(dict(r))
    default=[w for w in extra if w not in old][:16]
    raw,records,fixed={},{},{}
    def grade(n,data,passive):
        x=np.array([change(group,base,w) for w,y in data],np.int8)
        y=np.array([y for w,y in data])
        fresh=cold(x,y,b.G,prior)
        if n==16:
            check((fresh==g).all())
        records[n]={}
        for name in ('live','passive','four','lookup','two','poly','cut','restore','restart','simple','replay'):
            m=name if name in ('four','lookup','poly') else 'two'
            rows=passive if name=='passive' else data[:16] if name=='replay' else data
            body=expand(fresh,base,group) if name=='restart' else rule
            head=fit(body,m,slots,rows)
            if name=='simple':
                p=simple(body,head)
            elif name in ('two','poly','lookup','four'):
                p=compile_rule(body,m,slots,head)
            else:
                p=compact(body,head,name=='cut')
            frozen=(freeze_bytes if name in ('two','poly','lookup','four') else core)(p)
            if name!='restart':
                check(fixed.setdefault(name,frozen)==frozen)
            raw[n,name]=p.dump()
            records[n][name]=dict(head=head,bytes=len(p.dump()),ops=len(p.ops),cells=len(p.initial))
            if name=='restart':
                records[n][name]['g']=fresh.tolist()
        check(raw[n,'restore']==raw[n,'live'])
        check(sum(x!=y for x,y in zip(json.loads(raw[n,'live'])['nodes'],json.loads(raw[n,'cut'])['nodes']))==1)
    grade(16,r,r)
    later=r+[(w,ask(w)) for w in planned]
    passive=r+[(w,ask(w)) for w in default]
    check(len(dict(later))==len(dict(passive))==32)
    grade(32,later,passive)
    files=tests(32,[*b.words,*planned])
    unique=list(dict.fromkeys(raw.values()))
    preds=dict(zip(unique,run(unique,files),strict=True))
    labels=list(map(ask,files))
    for (n,name),p in raw.items():
        records[n][name]['correct']=sum(a==b for a,b in zip(preds[p],labels,strict=True))
    return dict(k=k,j=j,base=base,g=g.tolist(),slots=slots,trace=trace,rows=later,
                passive=passive[16:],arms=records,unique=len(unique))

def panel(h):
    start=time.monotonic()
    model=training(h,32)
    records=[play(h,j,k,model) for j in range(2) for k in ALL]
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    return dict(seed=h,model=model,records=records,parent=time.process_time(),
        child=u.ru_utime+u.ru_stime,elapsed=time.monotonic()-start,
        peak_parent=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_child=u.ru_maxrss)

if __name__=='__main__':
    results=panel(int(sys.argv[1]))
    with open(sys.argv[2],'x') as f:
        print(json.dumps(results,separators=(',',':')),file=f)
