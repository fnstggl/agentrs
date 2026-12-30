"""Cross a separately induced language with three existing acquisition tapes.
No new target probes. All solutions and comparisons use the same fitted head.
"""
from .practice import load,dump
from .infer import Generator
from .certificate import signature
from lab.interlock import compile_vm, all_programs,scores
from lab.induce_register import fresh
from interlock.host import Device,offers
from random import Random
from hashlib import sha256
from pathlib import Path
import numpy as np
import json,sys,subprocess,time,resource

def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def deploy(raw,rows,host):
    tests=host.test()
    outputs=json.loads(subprocess.check_output([sys.executable,'-I','-B','-S','interlock/child.py'],
                        input=json.dumps([raw,rows,tests]),text=True))
    target=sum(host.answer(w)<<j for j,w in enumerate(tests))
    return dict(outputs=outputs,score={k:128-(v[2]^target).bit_count() for k,v in outputs.items()})

def acquire(r,host,buyer,gen):
    rng=Random(918652+r['tape'])
    rows=[([rng.choice([0,63]) for _ in range(7)]+[63*(j%2)],v) for j,v in enumerate(r['replies'][:8])]
    tape=zip(r['choices'],r['replies'][8:]) if buyer=='original' else r['own'][buyer]['tape']
    assert len(rows)==8 and set(y for x,y in rows)=={0,1}
    pool=np.arange(len(gen.items))
    mat=gen.simulate(pool,[x for x,y in rows])
    work=mat.size
    log=[]
    for i,(index,reply) in enumerate(tape):
        W=offers(r['tape'],i)
        loss,heads=scores(mat,[v for w,v in rows])
        ok=loss==loss.min()
        pool,mat,heads=pool[ok],mat[ok],heads[ok]
        v=gen.simulate(pool,W)
        votes=np.take_along_axis(heads,v,axis=1)
        prob=votes.mean(0)
        choice=int(np.minimum(prob,1-prob).argmax())
        work+=v.size
        log.append(dict(size=len(pool),chosen=index,prediction=int(votes[:,index].sum()),info=choice,
                        votes=sha256(votes.tobytes()).hexdigest()))
        word=W[index]
        assert host.answer(word)==reply
        rows.append((word,reply))
        mat=np.column_stack((mat,v[:,index]))
    assert len(rows)==32 and all(host.answer(x)==y for x,y in rows)
    assert work<=10_000_000
    return rows,log,work

def run(r,buyer,gen):
    host=Device(r['group'],r['kind'],r['side'])
    t=time.process_time()
    rows,log,work=acquire(r,host,buyer,gen)
    chosen,counts={},{}
    for name in ('joined','whole','deleted'):
        chosen[name],counts[name]=gen.fit(rows[:16],name)
    j=chosen['joined']
    code,binding=gen.items[j]
    raw={k:gen.raw(i) for k,i in chosen.items()}
    raw.update(cut=gen.raw(j,'cut'),sham=gen.raw(j,'sham'),restore=gen.raw(j))
    cold=Generator(load(r['group']))
    again,bill=cold.fit(rows[:16][::-1])
    raw['reorder']=cold.raw(again)
    counts['reorder']=bill
    locked=dict(raw)
    results={}
    for n in (16,32):
        if n==32:
            k,counts['rebuild']=cold.fit(rows)
            raw['rebuild']=cold.raw(k)
            assert all(raw[key]==x for key,x in locked.items())
        idx,attempts,_=fresh(rows[:n],None,'best')
        raw['engineered']=compile_vm(all_programs()[idx])
        if n==16:raw['fixed16']=raw['engineered']
        counts['engineered'+str(n)]=dict(forecasts=attempts)
        results[str(n)]=deploy(raw,rows[:n],host)
        z=results[str(n)]['outputs']
        assert z['joined']==z['restore']==z['reorder']
        assert z['joined'][1:3]==z['sham'][1:3]
        if buyer=='original':
            assert z['engineered']==r['caps'][str(n)]['outputs']['best' if n==16 else 'best32']
    assert results['16']['outputs']['joined'][0]==results['32']['outputs']['joined'][0]
    ref=signature(compile_vm(host.reference())) if r['kind'] in ('latch','reset') else None
    return dict(buyer=buyer,group=r['group'],side=r['side'],kind=r['kind'],code=code,binding=binding,
                new=not bool(gen.practiced[j]),correct_language=signature(raw['joined'])==ref,
                log=log,counts=counts,acquisition=work,outputs=results,cpu=time.process_time()-t)

def recipient(r,gen,donor,misleading):
    recipient=Device(r['group'],r['kind'],r['side'],True)
    data=[(x,recipient.answer(x)) for x in offers(r['tape'],50)[::4]]
    raw={};work={}
    for key,mode,c in [('transfer','transfer',donor),('opposite','transfer',misleading),
                  ('deleted','deleted',None),('no_donor','joined',None),('restore','transfer',donor)]:
        i,work[key]=gen.fit(data,mode,c)
        raw[key]=gen.raw(i)
    res=deploy(raw,data,recipient)
    assert res['outputs']['transfer']==res['outputs']['restore']
    return dict(fits=res,work=work)

def group(h):
    t=time.process_time()
    gen=Generator(load(h))
    archive=[r for r in map(json.loads,Path('interlock/rows.jsonl').read_text().splitlines()) if r['group']==h]
    assert len(archive)==8
    records=[]
    for buyer in ('original','blind','information'):
        batch={(r['kind'],r['side']):run(r,buyer,gen) for r in archive}
        for r in archive:
            q=batch[r['kind'],r['side']]
            other=batch['reset' if r['kind']=='latch' else 'latch',r['side']]
            q['reuse']=recipient(r,gen,q['code'],other['code'])
            records.append(q)
    dump('audit'+str(h),records)
    print(json.dumps(dict(h=h,rows=len(records),parent=time.process_time()-t,
             child=sum(resource.getrusage(-1)[:2]),maxrss=resource.getrusage(0).ru_maxrss)),flush=True)
if __name__=='__main__':group(int(sys.argv[1]))
