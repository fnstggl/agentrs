"""Paired development, with a clean D01 deployment per cap."""
import sys
import time
import resource
import json
import subprocess
import numpy as np
from lab.bench import FEED,MASK,condition,select,masks_to_graph,probabilities,query
from lab.requirements import score_slots,choose
from lab.graph import check
from lab.equipment import emit
from work.route import canonical,commit_once,digest
from .host import world,outcomes,trial,goals
from .practice import GROUPS,TMP,ROOT
from .screen import KINDS,gather,public_design
from .rivals import competitor

TRAIN=[json.loads(s) for s in (ROOT/'practice.jsonl').read_bytes().splitlines()]


def deploy(raw,data,words,law):
    paid=[[trial(*k),y] for k,y in data]
    p=subprocess.run([sys.executable,'-I','-B','-S',str(ROOT/'child.py')],
                input=canonical([raw,paid,words]),stdout=subprocess.PIPE,check=True)
    outputs=json.loads(p.stdout)
    gold=sum(outcomes(law,w)[-1]<<j for j,w in enumerate(words))
    return dict(outputs=outputs,gold=gold,score={k:128-(gold^v[2]).bit_count() for k,v in outputs.items()})


def code(x,op='intact'):
    return emit(*masks_to_graph(x),op)


def cold(data,scores):
    # Search each anchor explicitly. Do not cache a posterior or a previous mask.
    flip=data[0][1][0]
    def consistent(i,m,use):
        for (j,stock,r),out in data:
            if j!=i:
                continue
            ok=int(stock&m==m)
            if out!=[ok^flip,(1 if r else ok*(1-use))^flip]:
                return False
        return True
    if all(consistent(i,int(m),0) for i,m in enumerate(FEED)):
        return [*map(int,FEED),0]
    options=[]
    for use in range(2):
        for c in range(8):
            plant=[]
            value=0.
            for i in range(5):
                possible=[(sum(scores[i,j] for j in range(8) if m>>j&1),int(m))
                      for m in MASK if m>>c&1 and consistent(i,int(m),use)]
                if not possible:
                    break
                v,m=max(possible,key=lambda a:a[0])
                value+=v
                plant.append(m)
            if len(plant)==5:
                options.append((value,plant+[use]))
    return max(options,key=lambda a:a[0])[1]


def active(ask,weight):
    rows,history=[],[]
    for n in range(32):
        if n<8:
            a=[n%5,255*(n%2),1]
        else:
            state=condition(rows)
            a=query(state,n-8,'shared')
            slot=score_slots(rows,weight)
            proposed=choose(rows,slot)
            history.append([a,probabilities(state)[a[0],a[1]].tolist(),proposed,
                            digest(canonical([rows,slot.tolist()]))])
        rows.append([a,ask(*a)])
    return rows,history


def execute(h,k):
    law=world(h,k)
    ask=lambda *key:outcomes(law,trial(*key))
    words=goals(h)
    prior={r['n']:r['weights'] for r in TRAIN if r['group']==h}
    weights=np.array(prior[10000]['live'])
    data,log=active(ask,weights)
    it=iter(data)
    def replay(*a):
        x,y=next(it)
        check(list(a)==x)
        return y
    audit=active(replay,weights)
    check(audit==(data,log))
    trees={'start':[*map(int,FEED),0],'identity':audit[1][8][2],'live':log[8][2]}
    caps={}
    slots={}
    for n in (16,32):
        rows=data[:n]
        s=score_slots(rows,weights)
        slots[n]=s.tolist()
        joint=condition(rows)
        local=condition(rows,False)
        medoid,pool,_=select(joint,public_design())
        suffix='' if n==16 else '32'
        trees['strong'+suffix]=competitor(joint)
        trees['medoid'+suffix]=medoid
        trees['independent'+suffix]=select(local,public_design())[0]
        trees['pooled'+suffix]=cold(rows,s)
        trees['reorder'+suffix]=choose(rows,s,reverse=True)
        if n==16:
            check(trees['live']==choose(rows,s))
            for name,key,w,peer in [('p100','live',100,True),('p1000','live',1000,True),
                       ('shuffle','shuffle',10000,True),('solo','solo',10000,False)]:
                trees[name]=choose(rows,score_slots(rows,np.array(prior[w][key]),peer))
            trees['zero']=choose(rows,s*0)
            trees['random']=pool[0].tolist()
            trees['local']=choose(rows,s,False)
        else:
            trees['revision']=choose(rows,s)
            trees['replay_old']=choose(rows[:16]*2,score_slots(rows[:16]*2,weights))
        raw={name:code(t) for name,t in trees.items()}
        raw.update({op:code(trees['live'],op) for op in ('cut','sham')})
        raw['restore']=code(trees['live'])
        raw['witness']=emit(*law[:2])
        caps[n]=deploy(raw,rows,words,law)
        o=caps[n]['outputs']
        check(o['restore']==o['identity']==o['live'] and o['sham'][1:3]==o['live'][1:3])
        check(caps[n]['score']['witness']==128)
    for name,v in caps[16]['outputs'].items():
        check(v[0]==caps[32]['outputs'][name][0])
    other={}
    for policy in ('local','blind'):
        alt,pre=gather(ask,policy)
        a=alt[:16]
        first=choose(a,score_slots(a,weights))
        raw={'learner':code(first),'strong':code(competitor(condition(a)))}
        other[policy]=dict(data=alt,pre=pre,charge=448,**deploy(raw,a,words,law))
    return dict(group=h,kind=k,rows=data,pre=log,trees=trees,slots=slots,charge=448,caps=caps,
                replay=digest(canonical(audit)),original=digest(canonical([data,log])),other=other)


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        for k in KINDS:
            file=TMP/f'case{h}-{k}.json'
            if not file.exists():
                t,w,c=time.process_time(),time.monotonic(),resource.getrusage(-1).ru_utime
                r=execute(h,k)
                r.update(cpu=time.process_time()-t,wall=time.monotonic()-w,
                         child=resource.getrusage(-1).ru_utime-c,peak=resource.getrusage(0).ru_maxrss)
                commit_once(file,canonical(r))
        print(h,flush=True)
