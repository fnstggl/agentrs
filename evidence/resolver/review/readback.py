"""Resolver histories, charged actions and independent D01 deployments."""
from collections import Counter
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
import numpy as np
from aliases.review.reference import check,canonical,sha,Machine
from bitcost.review.meter import allowed,timing

GROUPS=range(593400,593408)
LAWS=('Plain','Flip','Solo','Choose','Revise')
CAPS=(1,2,4,8,16,32)
STAGES=('16','frozen','cold')
MAIN=('passive','coverage','info')


def archive(folder,stage,buyer):
    raw=gzip.decompress((folder/f'{stage}-{buyer}.json.gz').read_bytes())
    rows=json.loads(raw)
    check(canonical(rows)==raw,'canonical')
    check([(r['g'],r['k']) for r in rows]==list(product(GROUPS,LAWS)),'membership')
    return rows


def draw(r,k):
    pool=list(range(10))
    out=[]
    for _ in range(k):
        j=r.randrange(len(pool))
        out.append(pool[j])
        pool[j]=pool[-1]
        pool.pop()
    return out


def site(g,k):
    r=Random(g)
    sets=[sorted(draw(r,3)) for _ in range(3)]
    code=r.getrandbits(1)
    if k in LAWS[:2]:
        code=int(k=='Flip')
    return sets,code


def goals(g):
    r=Random(g+800000)
    w=[[r.randrange(20) for _ in range(12+r.randrange(7))] for _ in range(128)]
    check(len(set(map(tuple,w)))==128,'distinct goals')
    return w


def validate(w,n=18):
    check(type(w) is list and len(w)<=n and all(type(j) is int and 0<=j<20 for j in w),'request')


def fixed(buyer):
    r=Random(325834)
    if buyer=='passive':
        q=[r.randrange(20) for _ in range(31*8)]
        return [[]]+[q[i:i+8] for i in range(0,len(q),8)]
    check(buyer=='coverage','fixed')
    q=[[]]
    for n in [1,2]:
        for i in draw(r,10):
            q.append([2*i,2*i+1][-n:])
    return q+[[2*i+r.randrange(2) for i in draw(r,8)] for _ in range(11)]


def vote(w,k,s):
    if k in LAWS[:2]:
        return int(bool(w)) and w[0]&1
    position=next((j for j in w if j>>1 in s),None)
    if position is None:
        return 0
    if k=='Revise':
        return next(j&1 for j in reversed(w) if (j^position)<2)
    return position&1


def truth(g,k,w):
    sets,reverse=site(g,k)
    if k=='Solo':
        sets=[sets[0]]*3
    return [2*sum(reverse^vote(x,k,s) for s in sets) for x in w]


def rules(g,k):
    sets,_=site(g,k)
    if k in LAWS[:2]:
        return [['Plain',[]]]*6
    if k=='Solo':
        return [['Choose',sets[0]]]*6
    return [[k,s] for s in sets]*2


def actions(x):
    m=sum(map(len,x))
    n=len(x)
    return dict(offers=m,fields=2*m,resets=n,requests=n,actions=m+2*n)


def history(row,buyer):
    g,k,record=row['g'],row['k'],row['data']
    x,y=record['x'],record['y']
    check(len(x)==len(y)==32 and not x[0] and all(type(t) is int and t in (0,1) for t in y),'prefix')
    check(row['sha']==sha([x,y]),'digest')
    for w in x:
        validate(w,8)
    check(row['bill']=={str(n):actions(x[:n]) for n in CAPS},'tariff')
    if buyer in MAIN[:2]:
        check(fixed(buyer)==x and record['events']==[] and record['work']==dict(probes=32),'schedule')
    sets,code=site(g,k)
    r=Random(300000+g)
    z=[r.randrange(3) for _ in x]
    check(y==[code^vote(w,k,sets[0 if k=='Solo' else j]) for w,j in zip(x,z)],'public replies')
    return x,y


def build(rules):
    check(type(rules) is list and len(rules)==6,'votes')
    nodes=[]
    def emit(*expr):
        q=list(expr)
        if q not in nodes:
            nodes.append(q)
        return nodes.index(q)
    def select(i,j,k):
        return emit('select',i,j,k)
    token=emit('input')
    fmt=emit('gather',token,[i>>1 for i in range(21)])
    value=emit('gather',token,[i&1 for i in range(21)])
    result=emit('constant',0)
    for i,(kind,s) in enumerate(rules):
        check(kind in ('Plain','Choose','Revise') and type(s) is list and sorted(set(s))==s and
              all(type(a) is int and 0<=a<10 for a in s) and (kind!='Plain' or not s),'rule')
        membership=emit('gather',fmt,[int(j in (range(10) if kind=='Plain' else s)) for j in range(11)])
        address=emit('read',2*i)
        flag=emit('read',2*i+1)
        first=emit('compare',address,emit('constant',-1))
        allowed=emit('compare',membership,emit('constant',1))
        emit('write',2*i,select(first,select(allowed,fmt,address),address))
        bound=select(emit('compare',address,fmt),value,flag) if kind=='Revise' else flag
        emit('write',2*i+1,select(first,select(allowed,value,flag),bound))
        result=emit('combine',result,flag)
    return canonical(dict(nodes=nodes,out=result,initial=[-1,0]*6))


@lru_cache(64)
def run(raw,words):
    machine=Machine(raw)
    check(machine.cost['nodes']<=240 and machine.cost['cells']<=24,'resource')
    sizes=list(map(len,words))
    check(min(sizes)>=0 and max(sizes)<=18,'duration')
    encoded=np.full((max(sizes)+1,len(words)),20,dtype=np.int64)
    for i,w in enumerate(words):
        validate(list(w))
        encoded[:len(w),i]=w
    trajectory=np.tile(machine.initial,(len(words),1))
    values=np.zeros(len(words),dtype=np.int64)
    for i,frame in enumerate(encoded):
        trajectory,out,_=machine.tick(trajectory,frame)
        selected=np.array(sizes)==i
        values[selected]=out[selected]
    check(values.min()>=0 and values.max()<=6,'range')
    return values.tolist(),machine.cost


def deploy(model,words):
    raw=build(model['rules']) if 'rules' in model else model['raw'].encode()
    digest=sha(raw)
    z,c=run(raw,tuple(map(tuple,words)))
    if 'rules' in model:
        check(z==[sum(vote(w,k,s) for k,s in model['rules']) for w in words],'decisions')
    check(model['sha']==digest and model['bytes']==c['bytes'],'program')
    if 'ops' in model:
        check((model['ops'],model['cells'])==(c['nodes'],c['cells']),'cost')
    return z,c


def assess(hash_,z,y,target,eligible=None):
    n=len(y)
    predict=[(6-q if y[0] else q) for q in z[32:]]
    errors=[abs(q-p) for q,p in zip(predict,target,strict=True)]
    ss=sum(e**2 for e in errors)
    q=1-ss/4608
    out=dict(sha=hash_,values=z[:n]+z[32:],head=y[0],pred=predict,hits=sum(e<2 for e in errors),
             ss=ss,quality=q)
    if eligible is not None:
        out.update(eligible=eligible,credit=q if eligible else 0)
    return out


def witness(g,k):
    if k in LAWS[:3]:
        return None
    sets,_=site(g,k)
    counts=[sum(j in s for s in sets) for j in range(10)]
    a=counts.index(0)
    b=counts.index(max(counts))
    probe=[[2*a+1,2*b],[2*a+1,2*b+1],[2*b],[2*b+1],[2*b,2*b+1]]
    probe += [t+[2*a]*(12-len(t)) for t in probe]
    earlier=[6*vote(t,'Plain',[]) for t in probe]
    votes={mode:[sum(vote(t,mode,s) for s in sets) for t in probe] for mode in LAWS[3:]}
    check(earlier==[6,6,0,6,0]*2,'collision')
    for mode in ('Plain',*LAWS[3:]):
        p=build(rules(g,mode))
        want=earlier if mode=='Plain' else [2*t for t in votes[mode]]
        check(run(p,tuple(map(tuple,probe)))[0]==want,'behavior')
    check(votes['Choose'][-1]==0 and votes['Revise'][-1]>0,'repeat')
    return dict(unavailable=a,shared=b,count=counts[b],words=probe,prior=earlier,unsigned_thirds=votes)


def oracle(folder,buyer):
    tapes=archive(folder,'tapes',buyer)
    refs=archive(folder,'grade-oracle',buyer)
    peaks=Counter()
    bill={n:Counter() for n in CAPS}
    pairs={}
    opposed=Counter()
    for tape,reference in zip(tapes,refs,strict=True):
        x,y=history(tape,buyer)
        allowed(reference['cost'],float('inf'))
        g,k=tape['g'],tape['k']
        pairs[g,k]=x,y
        w=goals(g)
        target=truth(g,k,w)
        check(target==reference['target'] and reference['goal_sha']==sha(w),'goals')
        check(witness(g,k)==reference['proof'] and reference['rules']==rules(g,k),'proof')
        model=dict(rules=rules(g,k),ops=reference['nodes'],cells=reference['cells'],
                   bytes=reference['bytes'],sha=reference['caps']['1']['sha'])
        z,c=deploy(model,x+w)
        peaks |= Counter(c)
        check([6-q if y[0] else q for q in z]==truth(g,k,x+w),'oracle')
        for n in CAPS:
            bill[n].update(actions(x[:n]))
        check(reference['caps']=={str(n):assess(model['sha'],z,y[:n],target) for n in CAPS},'head')
        wrong=[6-q for q in target]
        ss=sum((p-q)**2 for p,q in zip(wrong,target))
        check(reference['opposite']==wrong and reference['wrong_ss']==ss and
              min(abs(2*t-6) for t in target)>=2,'sentinel')
        opposed[k]+=ss
    divergence=[]
    for g in GROUPS:
        (u,y),(v,a)=[pairs[g,k] for k in LAWS[3:]]
        i=next((i for i in range(32) if y[i]!=a[i]),32)
        check(i>0 and u[:i+1]==v[:i+1],'paired')
        divergence.append(i+1 if i<32 else None)
    return dict(archives=[sha(tapes),sha(refs)],actions=bill,over=sum(not allowed(q['cost']) for q in tapes),
        purchase=timing(tapes),judge=timing(refs),opposite_ss=opposed,peak=peaks,refits=40*6,
        first_difference=divergence)


def solution(tape,fit,grade,buyer):
    x,y=history(tape,buyer)
    g,k=tape['g'],tape['k']
    w=goals(g)
    target=truth(g,k,w)
    allow=allowed(tape['cost'])
    allowed(grade['cost'],float('inf'))
    check(set(fit['caps'])=={'16','32'} and set(grade['caps'])==set(STAGES),'timing')
    names=fit['caps']['16']['models'].keys()
    check(all(st.keys()==names for st in grade['caps'].values()),'arms')
    records={a:[] for a in names}
    peaks=Counter()
    for n in (16,32):
        part=fit['caps'][str(n)]
        ok=allowed(part['cost']) and allow
        check(names==part['models'].keys() and part['sha']==sha([x[:n],y[:n]]),'lock')
        for arm,model in part['models'].items():
            z,c=deploy(model,x+w)
            peaks |= Counter(c)
            for label,j in ([('16',16),('frozen',32)] if n==16 else [('cold',32)]):
                rec=assess(model['sha'],z,y[:j],target,ok)
                check(grade['caps'][label][arm]==rec,'evaluation')
                records[arm].append([rec['ss'],rec['hits'],rec['credit'],int(not ok)])
    return records,peaks


def summarize(items):
    data=np.array(items)
    ss,hits,credit,failed=[data[:,:,i] for i in range(4)]
    when=np.where(hits[:,0,None]>=104,16,np.where(hits[:,1:]>=104,32,0))
    return dict(ss=ss.sum(0).astype(int).tolist(),hits=hits.sum(0).astype(int).tolist(),
                q=credit.mean(0).tolist(),solved=(hits>=104).sum(0).tolist(),
                crossings=sha(when.tolist()),censored=(when==0).sum(0).tolist(),
                capped=np.where(when,when,32).mean(0).tolist(),
                failed=failed.sum(0).astype(int).tolist(),traces=sha(items))


def suite(root,pair):
    engine,buyer=pair.split('-',1)
    x,f,d=[archive(root,s,buyer) for s in ('tapes',engine,'grade-'+engine)]
    groups={}
    graph=Counter()
    for tape,fit,grade in zip(x,f,d,strict=True):
        values,c=solution(tape,fit,grade,buyer)
        graph |= c
        for name,r in values.items():
            groups.setdefault(name,{k:[] for k in LAWS})[tape['k']].append(r)
    check(all(len(vals)==8 for group in groups.values() for vals in group.values()),'groups')
    return dict(archives=[sha(x),sha(f),sha(d)],exports=80*len(groups),forecasts=120*len(groups)*128,
            peak=graph,fit=timing([q for row in f for q in row['caps'].values()]),judge=timing(d),
            table={a:{k:summarize(v) for k,v in by.items()} for a,by in groups.items()})


def main(folder,args):
    pairs=args or ['search-'+b for b in MAIN]
    buyers=sorted(set(p.split('-',1)[1] for p in pairs))
    return dict(oracles={b:oracle(folder,b) for b in buyers},methods={p:suite(folder,p) for p in pairs})


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('resolver')
    print(canonical(main(folder,sys.argv[2:])).decode())
