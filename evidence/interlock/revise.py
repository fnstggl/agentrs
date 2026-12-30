"""Two paired post-hoc revisions on every previously recorded development instance."""
import json
import sys
from random import Random
from time import process_time,monotonic
import resource

import numpy as np
from .host import offers, Device
from .study import ROOT,TMP,PRIOR,GROUPS,ARMS,stage,score,ordered,transfer
from lab.interlock import compile_vm,all_programs,simulate,check
from lab.induce_register import fresh,sha
from lab.interlock_repair import operate,posterior,reference_design
from work.route import commit_once,canonical


def original(r):
    seed=r['tape']
    rng=Random(918652+seed)
    words=[[rng.choice([0,63]) for _ in range(7)]+[63*(j%2)] for j in range(8)]
    words.extend(offers(seed,j)[choice] for j,choice in enumerate(r['choices']))
    return list(zip(words,r['replies'],strict=True))


def rank_only(r,mass):
    h,k,b=r['group'],r['kind'],r['side']
    donor=Device(h,k,b)
    rows=original(r)
    g=all_programs()
    design=simulate(g,reference_design())
    priors=dict(learned=mass,uniform=np.ones_like(mass),
                contact=np.ones_like(mass),shuffle=np.roll(mass,1,axis=1))
    priors['contact'][3,0]=1.e6
    out={}
    for n in (16,32):
        idx={name:posterior(rows[:n],v,design)[0] for name,v in priors.items()}
        if n==16:
            keep=idx
        trees={name:g[i].tolist() for name,i in keep.items()}
        trees.update({'new_'+name:g[i].tolist() for name,i in idx.items()})
        # Supplying the invariant is a diagnostic only, never a live input.
        from .study import rebind
        f=donor.reference()[4:] if k in ('reset','latch') else [-1]*3
        trees['ceiling']=rebind(f,rows[:n])[0]
        result=stage({name:compile_vm(t) for name,t in trees.items()},rows[:n],donor.test())
        out[str(n)]=dict(trees=trees,score=score(result,list(map(donor.answer,donor.test()))))
    return out


def new_buyer(r,mass):
    h,k,b=r['group'],r['kind'],r['side']
    d=Device(h,k,b)
    initial=original(r)[:8]
    menu=lambda j:offers(r['tape'],j)
    g=all_programs()
    tic=process_time()
    rows,snap,history=operate(initial,menu,d.answer,mass)
    cpu=process_time()-tic
    copy=iter(rows[8:])
    def replay(w):
        a,y=next(copy)
        check(w==a)
        return y
    t=process_time()
    repeat=operate(initial,menu,replay,mass)
    audit=process_time()-t
    check((rows,snap,history)==repeat)
    t=process_time()
    alt,info,_=operate(initial,menu,d.answer,mass,'information')
    own=stage({'live':compile_vm(g[info[16][0]])},alt[:16],d.test())
    truth=list(map(d.answer,d.test()))
    controls=dict(live=g[snap[16][0]].tolist(),identity=g[repeat[1][16][0]].tolist(),
                  disabled=g[0].tolist())
    rank=np.array(PRIOR[h]['rank'])
    cost={'live':snap[32][2],'identity':snap[32][2]}
    for mode in ARMS:
        idx,c,_=fresh(rows[:16],rank,mode)
        controls[mode]=g[idx].tolist()
        cost[mode]=c
    for mode,tie in [('untrained',rank*0),('scrambled',np.array(PRIOR[h]['shuffle'])),('first',rank)]:
        original_fit=ordered(rows[:16],tie)[16]
        controls[mode]=original_fit['program']
        cost[mode]=original_fit['work']
    design=simulate(g,reference_design())
    idx=posterior(rows[:16],mass,design)[0]
    controls['recomputed']=g[idx].tolist()
    cost['recomputed']=len(g)*(128+16)
    raw={name:compile_vm(t) for name,t in controls.items()}
    raw.update({op:compile_vm(controls['live'],op) for op in ('sham','cut')})
    raw['restore']=compile_vm(controls['live'])
    caps={}
    for n in (16,32):
        if n==32:
            for mode in ('pooled','best','conventional'):
                idx,c,_=fresh(rows,rank,mode)
                controls[mode+'32']=g[idx].tolist()
                cost[mode+'32']=c
            controls['revision']=g[snap[32][0]].tolist()
            controls['recomputed32']=g[posterior(rows,mass,design)[0]].tolist()
            cost['recomputed32']=len(g)*(128+32)
            raw.update({name:compile_vm(t) for name,t in controls.items()})
        result=stage(raw,rows[:n],d.test())
        check(result['live']==result['identity']==result['restore'])
        check(result['live'][1:3]==result['sham'][1:3])
        caps[str(n)]=dict(score=score(result,truth),vm=result['live'])
    check(max(cost.values())<=10000000)
    return dict(snaps=snap,pre=history,labels=[y for _,y in rows],programs=controls,caps=caps,
                other=score(own,truth)['live'],other_choices=[w for w,y in alt[8:]],
                cost=cost,cpu=[cpu,audit,process_time()-t],units=320,identity=sha(repeat),
                live=sha([rows,snap,history]))


def run(h):
    mass=np.array(json.loads((TMP/f'prior{h}.json').read_bytes())['mass'])
    records=[r for r in map(json.loads,(ROOT/'rows.jsonl').read_text().splitlines()) if r['group']==h]
    for r in records:
        k,b=r['kind'],r['side']
        for label,fn in [('rank',rank_only),('ask',new_buyer)]:
            path=TMP/f'{label}-{h}-{k}-{b}.json'
            if not path.exists():
                t,w,c=process_time(),monotonic(),resource.getrusage(-1).ru_utime
                result=fn(r,mass)
                result.update(process=process_time()-t,wall=monotonic()-w,
                              child=resource.getrusage(-1).ru_utime-c)
                commit_once(path,canonical(result))
            r[label]=json.loads(path.read_bytes())
    rows=[]
    for r in records:
        k,b=r['kind'],r['side']
        other=next(a for a in records if a['kind']==('reset' if k=='latch' else 'latch') and a['side']==b)
        for label in ('rank','ask'):
            def fragment(z):
                tree=z['rank']['16']['trees']['learned'] if label=='rank' else z['ask']['programs']['live']
                return tree[4:]
            r[label]['reuse']=transfer(h,k,b,fragment(r),fragment(other),r['tape'])
        rows.append({name:r[name] for name in ('group','kind','side','rank','ask')})
    commit_once(TMP/f'follow{h}.jsonl',b''.join(canonical(r)+b'\n' for r in rows))
    print(h,[r['ask']['caps']['16']['score']['live'] for r in rows],flush=True)


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        if not (TMP/f'follow{h}.jsonl').exists():
            run(h)
