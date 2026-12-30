"""Development study. Single writer per unit and immutable checkpoints."""
import json
import random
import sys
import subprocess
import resource
import time
from pathlib import Path

import numpy as np
from lab.induce_register import fresh, search, sha
from lab.interlock import compile_vm, all_programs, scores, simulate, check
from work.route import canonical, commit_once, digest
from .host import Device,KINDS,offers

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
PRIOR={r['history']:r for r in map(json.loads,(ROOT/'training.jsonl').read_text().splitlines())}
ARMS=('start','library','pooled','restart','reorder','enumerate','random','conventional','practice','best')
GROUPS=tuple(range(20,28))
# Public randomization for reproducible development only, not secret or blinded.
TAPES=random.Random(27541).sample(range(100000,200000),16)


def stage(trees,rows,goals):
    p=subprocess.run([sys.executable,'-I','-B','-S',str(ROOT/'child.py')],
            input=canonical([trees,rows,goals]),stdout=subprocess.PIPE,check=True)
    return json.loads(p.stdout)


def score(results,truth):
    target=sum(v<<j for j,v in enumerate(truth))
    return {k:len(truth)-(values[2]^target).bit_count() for k,values in results.items()}


def rebind(fragment, data):
    g=all_programs()
    choices=np.arange(len(g))
    if fragment is not None:
        if fragment[0]<0:
            choices=choices[:6]
        else:
            choices=choices[(g[:,4:]==fragment).all(1)]
    x,y=zip(*data)
    diff,_=scores(simulate(g[choices],x),y)
    return g[choices[diff.argmin()]].tolist(),len(choices)*len(y)


def transfer(h,kind,side,fragment,wrong_donor,tape):
    recipient=Device(h,kind,side,True)
    words=offers(tape,50)[::4]
    data=[(x,recipient.answer(x)) for x in words]
    wrong=list(fragment)
    if wrong[0]>=0:
        wrong[1]=(wrong[1]+1)%3
    arms=dict(intact=fragment,restore=fragment,wrong=wrong,misleading=wrong_donor,
              deleted=[-1]*3,empty=None)
    trees,work={},{}
    for k,f in arms.items():
        trees[k],work[k]=rebind(f,data)
    out=stage({k:compile_vm(t) for k,t in trees.items()},data,recipient.test())
    check(out['intact']==out['restore'])
    return dict(tokens=arms,work=work,trees=trees,cost=80,labels=[y for _,y in data],
                score=score(out,list(map(recipient.answer,recipient.test()))),outputs=out)


def collect(device,tape,mode='learned',record=None,owner=None):
    params=PRIOR[device.group]
    prior=np.array(params['rank'])
    if mode=='untrained':
        prior*=0
    if mode=='scrambled':
        prior=np.array(params['shuffle'])
    log=[]
    received=[]
    def ask(w):
        check(len(log)==len(received)+1 and log[-1]['word']==w)
        if record is None:
            y=device.answer(w)
        else:
            x,y=record[len(received)+8]
            check(w==x)
        received.append(y)
        return y
    rng = random.Random(918652+tape)
    initial = record[:8] if record is not None else []
    if record is None:
        for j in range(8):
            word=[rng.choice([0,63]) for _ in range(7)]+[63*(j%2)]
            initial.append((word,device.answer(word)))
    def option(j):
        return offers(tape,j)
    if owner is None:
        data,snap=search(initial,option,ask,log.append,prior,np.array(params['buyer']),mode)
    else:
        data=owner
        snap=ordered(owner,prior)
    return data,snap,log


def ordered(rows,prior):
    """Reopen the candidate store using a fixed, externally supplied transcript."""
    from lab.induce_register import select,update
    g=all_programs()
    words,y=zip(*rows)
    # Only materialize each prefix's predictions before its decision.
    pool=np.arange(len(g))
    mat=simulate(g,words[:8])
    effort=mat.size
    bank=[]
    snaps={}
    for n in range(8,len(rows)+1):
        if n>8:
            mat=np.column_stack((mat,simulate(g[pool],[words[n-1]])[:,0]))
            effort+=len(pool)
        pool,_,rank,mat,e=update(mat,y[:n],pool,prior,bank)
        check(e==0)
        bank=select(pool,rank)
        if n in (8,12,16,24,32):
            snaps[n]=dict(program=g[bank[0]].tolist(),bank=bank,remaining=len(pool),work=effort)
    return snaps


def trial(h,kind,side):
    device=Device(h,kind,side)
    tape=TAPES[(h-20)*2+side]
    p=PRIOR[h]
    rank=np.array(p['rank'])
    start=time.process_time()
    data,snap,events=collect(device,tape)
    live_time=time.process_time()-start
    t=time.process_time()
    replica=collect(device,tape,record=data)
    replay_time=time.process_time()-t
    check((data,snap,events)==replica)
    goals=device.test()
    truth=list(map(device.answer,goals))
    g=all_programs()
    tree=snap[16]['program']
    selects=dict(live=tree,identity=replica[1][16]['program'])
    cost=dict(live=snap[32]['work'],identity=replica[1][32]['work'])
    seconds=dict(live=live_time,identity=replay_time)
    for mode in ARMS:
        before=time.process_time()
        idx,c,_=fresh(data[:16],rank,mode)
        selects[mode]=g[idx].tolist()
        cost[mode]=c
        seconds[mode]=time.process_time()-before
    for mode in ('untrained','scrambled'):
        before=time.process_time()
        result=collect(device,tape,mode,owner=data[:16])[1][16]
        selects[mode]=result['program']
        cost[mode]=result['work']
        seconds[mode]=time.process_time()-before
    selects['disabled']=g[0].tolist()
    cost['disabled']=16
    raw={k:compile_vm(t) for k,t in selects.items()}
    for op in ('cut','sham','restore'):
        raw[op]=compile_vm(tree,op if op!='restore' else 'intact')
    caps={}
    for n in (16,32):
        if n==32:
            for mode,key in [('pooled','rebuild'),('conventional','centroid32'),('best','best32')]:
                before=time.process_time()
                idx,c,_=fresh(data,rank,mode)
                seconds[key]=time.process_time()-before
                selects[key]=g[idx].tolist()
                cost[key]=c
                raw[key]=compile_vm(selects[key])
            prior16=ordered(data[:16],rank)[16]
            check(prior16['program']==tree)
            old=ordered(data[:16]*2,rank)
            for tag,choice in [('revision',snap[32]),('neutral',prior16),('old',old[32])]:
                selects[tag]=choice['program']
                raw[tag]=compile_vm(selects[tag])
                cost[tag]=choice['work']
        out=stage(raw,data[:n],goals)
        check(out['live']==out['identity']==out['restore'] and out['live'][1:3]==out['sham'][1:3])
        caps[str(n)]=dict(score=score(out,truth),outputs=out)
    # A different buyer gets a separate transcript. Fit identical downstream solver.
    own={}
    for mode in ('blind','information'):
        other,summary,log=collect(device,tape,mode)
        spec=summary[16]['program']
        a=stage({'chosen':compile_vm(spec)},other[:16],goals)
        b=stage({'chosen':compile_vm(spec)},other,goals)
        own[mode]=dict(tape=[[r['choice'],pair[1]] for r,pair in zip(log,other[8:])],
                        tree=spec,score=[score(x,truth)['chosen'] for x in (a,b)],
                        work=summary[32]['work'],charge=320)
    check(max(cost.values())<=10000000)
    return dict(group=h,kind=kind,side=side,tape=tape,choices=[r['choice'] for r in events],
                forecasts=[r['pred'] for r in events],predicted_pairs=[e['anticipated'] for e in events],
                replies=[y for _,y in data],commitments=[sha(e) for e in events],
                prior=sha(p),states=snap,trees=selects,charge=320,own=own,work=cost,
                cpu=seconds,caps=caps,live=sha([data,snap,events]),identity=sha(replica))


def fingerprint():
    files=['interlock/'+f for f in ('child.py','study.py','train.py','training.jsonl','host.py',
                                   'CONTRACT.md','development.md')]
    files+=['lab/induce_register.py','lab/interlock.py','lab/graph.py']
    return digest(canonical({f:digest(Path(f).read_bytes()) for f in files}))


def group(h):
    sig=fingerprint()
    TMP.mkdir(exist_ok=True)
    rows={}
    for side in range(2):
        for k in KINDS:
            file=TMP/f'{h}-{k}-{side}.json'
            if not file.exists():
                t,w,c=time.process_time(),time.monotonic(),resource.getrusage(-1).ru_utime
                row=trial(h,k,side)
                row.update(signature=sig,total_cpu=time.process_time()-t,wall=time.monotonic()-w,
                           peak=resource.getrusage(0).ru_maxrss,child_cpu=resource.getrusage(-1).ru_utime-c)
                commit_once(file,canonical(row))
            r=json.loads(file.read_bytes())
            check((r['group'],r['kind'],r['side'],r['signature'])==(h,k,side,sig))
            rows[k,side]=r
        for k in KINDS:
            r=rows[k,side]
            alt=rows['reset' if k=='latch' else 'latch',side]
            r['transfer']=transfer(h,k,side,r['trees']['live'][4:],alt['trees']['live'][4:],r['tape'])
    commit_once(TMP/f'{h}.jsonl',b''.join(canonical(x)+b'\n' for x in rows.values()))
    print(h,[r['caps']['16']['score']['live'] for r in rows.values()],flush=True)


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        if not (TMP/f'{h}.jsonl').exists():
            group(h)
