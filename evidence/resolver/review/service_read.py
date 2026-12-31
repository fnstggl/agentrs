"""Verify retained state and charged operating schedules of the weighted resolver."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import json
import sys
import numpy as np
from resolver.quantize import optimize
if __package__:
    from . import quantized_read as q
else:
    import quantized_read as q
m,t,a=q.m,q.t,q.a
check=m.check
TIMES=(4,8,16,32)
METHODS=('live','restart','rebuild','cache','counts')
SCHEDULES={'four':TIMES,'one':(32,)}


def library(path):
    core=ct.CDLL(str(Path(path).resolve())).deadline
    core.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    core.restype=ct.c_int
    return core


def binary_product(u,v):
    # Reproduce the public kernel rounding order for optimizer ties.
    source=np.arange(1210)//10
    key=np.arange(1210)%10
    def mapping(term,addr):
        r,m=term
        enabled=np.where(m&(1<<key),np.where(addr==10,1,np.where(addr==key,2,4)),0)
        return np.where(enabled&r,key,addr),(8*enabled&r)>0
    addr1,put1=mapping(u,source//11)
    addr2,put2=mapping(v,source%11)
    out=11*addr1+addr2
    z=np.zeros((121,5))
    z[-1,0]=1.
    total=0.
    for i in range(18):
        p,left,right,both,same=z[source].T
        z.fill(0.)
        on1=np.where(put1,p,left)
        on2=np.where(put2,p,right)
        updated=np.column_stack([p,on1,on2,np.where(put1,on2,np.where(put2,left,both)),
                     np.where(put1&put2,p,np.where(put1|put2,0.,same))])
        np.add.at(z,out,.1*updated)
        if i>=11:
            for val in z[:,3]+z[:,4]:
                total+=float(val)
    return total/28


@lru_cache(None)
def rounded(classes):
    exact=a.r.table(classes)
    k=np.zeros_like(exact)
    vec=np.array(t.PREDICATES)
    common=np.array([j.bit_count() for j in range(1024)])[vec[:,None]&vec]
    k[0,0]=.5
    for i,r in enumerate(classes):
        x=slice(120*i+1,120*i+121)
        k[x,0]=k[0,x]=binary_product(t.START,(r,7))
        for j,s in enumerate(classes[:i+1]):
            y=slice(120*j+1,120*j+121)
            scores=[binary_product((r,7),(s,7<<(3-k))) for k in range(4)]
            k[x,y]=k[y,x]=np.array(scores)[common]
    check(np.max(abs(exact-k))<1e-13,'kernel')
    return k


def replies(x,terms):
    # Direct token recurrence on every public three-item term.
    return np.array([t.outputs(term,tuple(map(tuple,x))) for term in terms[1:]],np.int8).T.copy()


def integrate(core,x,y,z,p,event):
    n=len(y)
    normalized=np.array(y)^y[0]
    plain=int(all((line[0]&1 if line else 0)==bit for line,bit in zip(x,normalized)))
    fail=np.zeros(z.shape[1],np.uint32)
    for i in range(n):
        fail|=(z[i]!=normalized[i]).astype(np.uint32)<<i
    bits=fail^np.uint32((1<<n)-1)
    mass=np.zeros((12,2,120))
    check(core(n,12,fail.ctypes.data,mass.ctypes.data)==0,'marginalization')
    raw=p*np.r_[plain,mass.sum(2).ravel()]
    evidence=raw.sum(1)
    mode=raw/evidence[:,None]
    weights=p[:,1:].reshape(4,12,2,1)
    belief=np.column_stack([raw[:,0],(weights*mass).sum(2).reshape(4,-1)])/evidence[:,None]
    check(event['evidence']==evidence.tolist() and event['weights']==mode.tolist()
          and event['mass']==m.sha(belief.tobytes()),'posterior')
    return belief,mode,evidence,bits,plain


def payloads(core,x,y,z,p,events):
    n=len(x)
    post,mode,total,bits,plain=integrate(core,x,y,z,p,events[-1])
    state= m.canonical([x,y,events])+z.tobytes()+post.tobytes()+mode.tobytes()+total.tobytes()
    return post,dict(live=state,cache=z.tobytes()+m.canonical([n]),
        counts=bits.tobytes()+m.canonical([plain,n,y[0]]),rebuild=b'',restart=b'')


def expected(pool,gram,terms,posterior,x,y,goals,target,distilled):
    n=len(x)
    # Reuse the public quantizer for exact work accounting only. Its input
    # here comes from a separate integration and a separately built kernel.
    dot=posterior@gram
    trial=optimize(gram[np.ix_(pool,pool)],dot[0,pool],float(posterior[0]@dot[0]))
    slots=[list(terms[pool[j]]) for j in trial['v']]
    raw=q.build(slots,trial['w'])
    c=m.Machine(raw).cost
    spec=dict(terms=slots,w=trial['w'],sha=m.sha(raw),raw=raw.decode(),bytes=len(raw),
              ops=c['nodes'],cells=c['cells'])
    if n>=16:
        part=distilled['caps'][str(n)]
        check(spec==part['models']['weighted'] and trial['work']==part['bill']['programs']['weighted']['work'],
              'earlier selection')
    z,_,_=q.decode(spec,tuple(map(tuple,x+goals)))
    record=m.assess(spec['sha'],z[:n]+[0]*(32-n)+z[n:],y,target)
    grade=dict(score=record['quality'],sha=m.sha(record))
    info=dict(terms=slots,w=trial['w'],sha=spec['sha'],size=len(raw),head=y[0],
              prefix=m.sha([x,y]),belief=m.sha(posterior.tobytes()))
    return info,grade,trial['work']


def canonical_work(core,training,tape,learned,distilled):
    x,y=m.history(tape,'challenge')
    g,k=tape['g'],tape['k']
    classes=tuple(z[0] for z in training['catalog']['classes'])
    terms=t.codebook(training)
    gram=rounded(classes)
    p=t.weights(training,(g-m.GROUPS.start)%4)
    support=t.crossing(p)['live'][1]
    pool=[0]+[j for h in support for j in range(h*120+1,h*120+121)]
    z=replies(x,terms)
    events=learned['caps']['32']['bill']['events']
    goals=m.goals(g)
    target=m.truth(g,k,goals)
    result={}
    for n in TIMES:
        sub=x[:n],y[:n]
        post,payload=payloads(core,*sub,z[:n],p,events[:n])
        output,grade,work=expected(pool,gram,terms,post,*sub,goals,target,distilled)
        result[n]=payload,output,grade,work
    return result


def case(trial,grade,source,setup):
    g,k=trial['g'],trial['k']
    start=(g+m.LAWS.index(k))%len(METHODS)
    expected_order=list(METHODS[start:]+METHODS[:start])
    check(trial['order']==expected_order and trial['h']==(g-593400)%4,'order')
    entries={schedule+'-'+tag for schedule in SCHEDULES for tag in METHODS}
    check(entries==set(trial['requests'])==set(grade['grades']),'arms')
    m.allowed(grade['cost'],float('inf'))
    out={}
    for schedule,times in SCHEDULES.items():
        for tag in METHODS:
            key=schedule+'-'+tag
            req=trial['requests'][key]
            clocks=req['cost']
            charged=clocks['cpu']+setup['cpu']
            ok=m.allowed(clocks,float('inf')) and charged<=15*len(times) and setup['kib']<=4194304
            check(set(map(str,times))==set(req['calls'])==set(grade['grades'][key]),'coverage')
            used=Counter()
            memory=[]
            cost=0.
            old=0
            for n in times:
                payload,decision,quality,base=source[n]
                answers=grade['grades'][key][str(n)]
                received=req['calls'][str(n)]
                raw=payload[tag]
                charge=received['clock']
                work=Counter(base)
                fresh=n if tag in ('restart','rebuild') else n-old
                online=tag in ('live','restart')
                work.update(rows=fresh,integrations=fresh if online else 1)
                if online:
                    work.update(provisional=fresh)
                check(received==dict(**decision,work=dict(work),state=m.sha(raw),memory=len(raw),clock=charge),
                      'decision, work or retained bytes')
                check(quality==answers,'service grade')
                cost+=charge['cpu']
                ok=ok and m.allowed(charge,15-(0 if old else setup['cpu']))
                old=n
                used.update(work)
                memory.append(len(raw))
            check(cost<=clocks['cpu']+1e-9,'nested time')
            out[key]=dict(charged=charged,cost=clocks,h=trial['h'],work=used,peak=max(memory),failed=int(not ok))
    return out


def check_cache(folder,core):
    names=('tapes','distill','service','grade-service')
    tape,distilled,trials,grades,learned=[m.archive(folder,key,'challenge') for key in (*names,'learned')]
    training=json.loads((folder/'learning.json').read_bytes())
    setup=json.loads((folder/'service_setup.json').read_bytes())
    m.allowed(setup,float('inf'))
    raw=(folder/'cache.json').read_bytes()
    report=json.loads(raw)
    sources={stage:m.sha((folder/f'{stage}-challenge.json.gz').read_bytes()) for stage in names}
    check(report['archives']==sources and report['setup']==setup and m.timing(grades)==report['grade'],
          'references')
    cases=[]
    for t0,d,s,z,l in zip(tape,distilled,trials,grades,learned,strict=True):
        cases.append(case(s,z,canonical_work(core,training,t0,l,d),setup))
    ledger={}
    for name,deadlines in SCHEDULES.items():
        summary={}
        for arm in METHODS:
            label=name+'-'+arm
            rows=[s[label] for s in cases]
            work=Counter()
            prices=[0.]*4
            for row in rows:
                prices[row['h']]+=row['charged']
                work.update(row['work'])
            summary[arm]=dict(counts=dict(work),peak=max(s['peak'] for s in rows),by_h=prices,
                    calls=len(rows)*len(deadlines),failed=sum(z['failed'] for z in rows),charged=sum(prices),
                    **m.timing(rows))
        check(summary==report['schedules'][name]['records'],'work or timing summaries')
        current=summary['live']
        for arm,v in summary.items():
            savings=[1-x/y for x,y in zip(current['by_h'],v['by_h'])]
            check(report['schedules'][name]['compare'][arm]==
                  dict(saving=1-current['charged']/v['charged'],by_h=savings),'savings')
        best=min(METHODS[1:],key=lambda tag:summary[tag]['charged'])
        ledger[name]=dict(records=summary,fastest_alternative=best,
                live_saving=report['schedules'][name]['compare'][best])
    return dict(raw=m.sha(raw),additional=m.sha(learned),setup=setup,ledger=ledger,
                calls=1000,distinct=160,group_matches=40)


if __name__=='__main__':
    path=Path(sys.argv[2]) if len(sys.argv)>2 else Path('resolver')
    print(m.canonical(check_cache(path,library(sys.argv[1]))).decode())
