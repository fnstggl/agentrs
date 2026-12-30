"""Purchase and seal programs on new strips before requesting late evidence."""
import ctypes as ct
import json
import resource
import sys
from time import process_time,monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import bid,model,pooled,compile as graph,register,checkpoint,course,tutor,buyer
from .acquire import TMP,ROOT,host,sha

PANEL=range(100,108)


def select(bank,mass,stats):
    # The pooled solver with the same samples available for compression.
    n=len(bank)
    data=(ct.c_uint8*(33*n))(*(v for a,b,m in bank for v in [*a,*b,m]))
    values=(ct.c_double*n)(*mass)
    quality=(ct.c_double*n)()
    signatures=ct.c_longlong()
    j=pooled._native()[1](data,values,n,quality,ct.byref(signatures))
    check(0<=j<n)
    stats.update(predictions=n*(n-1)//2,signatures=signatures.value,agreement=quality[j],selected=j)
    return bank[j]


def program(z):
    if z is None:
        return None
    return register.build(z) if isinstance(z,dict) else graph.build(z)


def export(z):
    return None if z is None else digest(program(z).dump().encode())


def infer(rows):
    tick=process_time()
    raw,flip=graph.normalize(rows)
    keep=model.fits(graph.OLD,raw)
    specs,control=model.solve(raw)
    a=process_time()
    bank,mass,solver=pooled.bank(raw)
    specs['pooled']=select(bank,mass,solver)
    b=process_time()
    x,y=register.features(bank,mass)
    specs['dense']=register.dense(x,y)
    specs['cluster'],iters=register.classical(x,y)
    c=process_time()
    inverse=checkpoint.fit('exact',rows)
    soft=checkpoint.fit('soft',rows)
    specs.update(exact=inverse['spec'],soft=soft['spec'])
    d=process_time()
    pred={k:graph.OLD if keep else p for k,p in specs.items()}
    pred.update({'raw_'+k:p for k,p in specs.items() if k in ('pooled','soft','exact','cluster','dense')})
    hashes={k:export(v) for k,v in pred.items()}
    for k,out in [('exact',inverse),('soft',soft)]:
        check(hashes[k]==out['hash'] and hashes['raw_'+k]==out['raw_hash'])
    return dict(paid=sha(rows),head=flip,keep=keep,control=control,solver=solver,programs=bank,
            mass=mass,cluster_steps=iters,exact=inverse,soft=soft,raw=specs,hashes=hashes,
            times=dict(control=a-tick,pooled=b-a,projection=c-b,challengers=d-c,export=process_time()-d),
            cpu=process_time()-tick)


def process_fit(h,k,b,rows):
    # Only identical transcripts within one group and law can share a fit.
    key=sha(rows)
    p=TMP/f'mfit-{h}-{k}-{key}.json'
    if not p.exists():
        commit_once(p,canonical(dict(owner=b,fit=infer(rows))))
    record=json.loads(p.read_bytes())
    fit=record['fit']
    check((fit['paid'],fit['head'])==(key,int(rows[0][1]==64)))
    return dict(owner=record['owner'],paid=key,seal=sha(fit))


def fit(h,k,rows):
    p=TMP/f'mfit-{h}-{k}-{sha(rows)}.json'
    return json.loads(p.read_bytes())['fit']


def filepath(h,k,b,stage):
    return TMP/f'measure-{h}-{k}-{b}-{stage}.json'


def opening(h,k,b,nets,weights,ask):
    tick,w=process_time(),monotonic()
    start,passive,_=host.public(h)
    plan=buyer.fixed(start,host.words(h,'coded',7,4))
    rows=[[q,ask(q)] for q in start]
    log=[]
    for j in range(8,16):
        t=process_time()
        choice=bid.decide(b,rows,start,passive,plan,nets)
        seal=sha(choice)
        work=process_time()-t
        q=choice['question']
        r=ask(q)
        p=choice['expected'][64-r if choice['head'] else r]
        rows.append([q,r])
        log.append(dict(seal=seal,decision=choice,prob=p,cpu=work))
    buy=process_time()-tick
    frozen=process_fit(h,k,b,rows)
    return dict(group=h,kind=k,buyer=b,weights=weights,paid=rows,log=log,lock=frozen,
                buyer_cpu=buy,cpu=process_time()-tick,wall=monotonic()-w)


def late(h,k,b,before,ask):
    t,w=process_time(),monotonic()
    seal=sha(before)
    rows=before['paid']+[[q,ask(q)] for q in host.public(h)[2]]
    after=process_fit(h,k,b,rows)
    check(sha(before)==seal)
    return dict(group=h,kind=k,buyer=b,paid=rows,seal=seal,late=after,
             cpu=process_time()-t,wall=monotonic()-w,peak=resource.getrusage(0).ru_maxrss)


def read(h,k,b):
    a,d=[json.loads(filepath(h,k,b,n).read_bytes()) for n in (16,32)]
    for n,r in [(16,a),(32,d)]:
        check((r['group'],r['kind'],r['buyer'],len(r['paid']))==(h,k,b,n))
        f=r['lock' if n==16 else 'late']
        check(f['paid']==sha(r['paid']) and f['seal']==sha(fit(h,k,r['paid'])))
    check(d['paid'][:16]==a['paid'] and d['seal']==sha(a) and len(a['log'])==8)
    for j,z in enumerate(a['log'],8):
        c=z['decision']
        check(z['seal']==sha(c) and c['prefix']==sha(a['paid'][:j]))
        check(c['question']==a['paid'][j][0])
    return a,d


def run(h):
    check(h in PANEL)
    tutor.configure()
    nets,weights=course.parameters(h-100)
    for k,(ref,flip) in host.group(h).items():
        def ask(q):
            return host.read(ref,flip,q)
        for b in bid.POLICIES:
            early=filepath(h,k,b,16)
            if not early.exists():
                commit_once(early,canonical(opening(h,k,b,nets,weights,ask)))
            a=json.loads(early.read_bytes())
            check(a['weights']==weights and sha(fit(h,k,a['paid']))==a['lock']['seal'])
            last=filepath(h,k,b,32)
            if not last.exists():
                commit_once(last,canonical(late(h,k,b,a,ask)))
            a,d=read(h,k,b)
            print(h,k,b,round(a['cpu']+d['cpu'],3),flush=True)


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        run(h)
