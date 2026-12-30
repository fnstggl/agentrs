"""Post-acquisition scoring. No calls to an induction or action selector."""
import json
import time
from pathlib import Path
import numpy as np
from lab.graph import Program,check
from lab.integer_batch import run
from lab.shuttle import fit,frame,compile_rule
from work.route import canonical,commit_once,digest
from .device import cases,goals,operate
from .dynamics import simulate,difference


def spec(v):
    kind,orders,x,z,flip=v
    return kind,tuple(tuple(p) for p in orders),x,z,flip


def assess(rule,raw,head,rows,true,words,expected,frames):
    vm=Program.load(raw)
    check(raw==vm.dump()==compile_rule(rule).dump())
    body=run(vm,frames)[:,8:]
    loads=np.array([u for u,w in words],dtype=np.uint16)
    keys=np.array([w for u,w in words],dtype=np.uint8)
    forecast=simulate((*rule[:-1],0),loads,keys)
    check(np.array_equal(body,(forecast[:,None]>>np.arange(12))&1))
    check(vm.run(tuple(map(int,frames[0])))[8:]==body[0].tolist())
    pred=np.array(head)[body]
    good=pred==expected
    training=run(vm,np.array([frame(u,w) for u,w,y in rows]))[:,8:]
    correct=int((np.array(head)[training]==np.asarray([y for u,w,y in rows])).sum())
    if head[0]==head[1]:
        wit=(255 if head[0]==true[-1] else 0,(0,))
    else:
        wit=difference(true,(*rule[:-1],head[0]))
    if wit:
        u,w=wit
        check(operate(true,u,w)[-1]!=head[vm.run(frame(u,w))[-1]])
    return dict(head=head,train=correct,exact=wit is None,first=wit,
                hits=int(good[:,-1].sum()),whole=int(good.all(axis=1).sum()),
                outputs=digest(pred.astype(np.uint8).tobytes()),
                final=''.join(map(str,pred[:,-1])))


def judge(record,group,category):
    true=cases(group)[category]
    words=goals(group)
    rows=[(u,tuple(w),tuple(y)) for u,w,y in record['rows']]
    check(len(rows)==32 and all(operate(true,u,w)==y for u,w,y in rows))
    for (u,w,y),act in zip(rows,record['actions'],strict=True):
        check(digest(canonical([u,w,act['forecast']]))==act['pre'])
    frames=np.array([frame(u,w) for u,w in words])
    expected=np.array([operate(true,u,w) for u,w in words])
    result=dict(transcript=digest(canonical(rows)),forecast=digest(canonical(record['actions'])))
    for k in [16,32]:
        v=record['fit'][str(k)]
        pool=list(map(spec,v['models']))
        check(digest(canonical(pool))==v['stats']['bank'])
        check(all(operate(s,u,w)==y for s in pool for u,w,y in rows[:k]))
        if v['stats']['cost']['complete']:
            check(true in pool)
        result[str(k)]=dict(inclusion=true in pool,stats=v['stats'],arms=v['arms'],
                            early=digest(canonical(v)),pool={})
        for name,item in v['pool'].items():
            raw=item['raw']
            check(digest(raw.encode())==name)
            rec={}
            for cutoff in ([16,32] if k==16 else [32]):
                head=fit(raw,rows[:cutoff])
                if cutoff==k:
                    check(tuple(item['head'])==head)
                rec[str(cutoff)]=assess(spec(item['rule']),raw,head,rows[:cutoff],
                                        true,words,expected,frames)
            result[str(k)]['pool'][name]=rec
    return result


def grade_folder(src,dest,schedules,engine):
    dest.mkdir(exist_ok=True,parents=True)
    lock=['shuttle/'+k+'.py' for k in ['evaluate','device','dynamics']]+[
        'lab/integer_batch.py','lab/shuttle.py','lab/graph.py','bookflow/compile.py']
    commit_once(dest/'key',canonical([digest(Path(k).read_bytes()) for k in lock]))
    for name in schedules:
        for g in range(8):
            for kind in cases(g):
                p=f'{g}-{kind}-{name}-{engine}.json'
                if (dest/p).exists():
                    continue
                v=json.loads((src/p).read_bytes())[0]
                start=time.process_time()
                rec=judge(v,g,kind)
                commit_once(dest/p,canonical([rec,time.process_time()-start]))
            print(name,g,flush=True)


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('reads',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('schedules',nargs='+')
    p.add_argument('--engine',default='sat')
    o=p.parse_args()
    grade_folder(o.reads,o.out,o.schedules,o.engine)
