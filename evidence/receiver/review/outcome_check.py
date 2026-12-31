"""Replay acquired messages and deployments. No buyer or solver calls."""
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
import json
import sys

from receiver.review import grade_check as g, preflight_check as p, prefix_limit as bound
from receiver.review.preflight_check import check, sha, wire


BUYERS = ('seek','toggle')
STAGES = ('buy','16','32')
EXTRA = ('receiver/inquiry.py','receiver/review/toggle.cpp','receiver/review/toggle.py',
         'lab/retry_credit.py','receiver/practice.md','receiver/train.py')


def stamp(root):
    home=Path(g.__file__).resolve().parents[2]
    key=g.load(root/'buy/seek/key')
    files={name:sha((home/name).read_bytes()) for name in [*g.FILES,*EXTRA]}
    check(isinstance(key['learned'],str) and len(bytes.fromhex(key['learned']))==32,'tag')
    check(key==dict(files,learned=key['learned']),'source bytes')
    steps=root/'paired-live/steps.json'
    if steps.is_file():
        rows=json.loads(steps.read_bytes())
        check(len(rows)==500 and rows[-1]['key']==key['learned'],'tag vs last update')
    names={f'{i}-{k}.json' for i in range(16) for k in g.KINDS}
    for b in BUYERS:
        for stage in STAGES:
            path=root/stage/b
            check(g.load(path/'key')==key and {f.name for f in path.glob('*.json')}==names,
                  'source and coverage '+str(path))
    return sha(key)


def transcript(b,tape,history):
    x,y,events=tape['x'],tape['y'],tape['events']
    check(len(x)==len(y)==len(events)==32 and x[:2]==g.OPEN,'openings')
    check(all(type(z)==int and z in (0,1) for z in y),'signed bits')
    check(wire(tape['bill'])==wire(p.charges(x)),'purchase bill')
    used=set()
    for i,(q,e) in enumerate(zip(x,events)):
        s=e['stats']
        before=sha([x[:i],y[:i],q,s])
        check(e==dict(stats=s,before=before),'pre-reply digest')
        key=b,sha([x[:i],y[:i]])
        check(history.setdefault(key,before)==before,'history mismatch')
        if i<2:
            check(s=={},'commissioning')
        else:
            code=g.action(q)
            check(code not in used and s['action']==code and s['paid']==i,'recorded action')
            check(s['sign']==1-y[0] and s['route']==(y[0]!=y[1]),'opening interpretation')
            check(0<=s['one_units']<=s['prior_units'] and
                  (s['one_units'] if y[i] else s['prior_units']-s['one_units'])>0,
                  'impossible signed answer')
            used.add(code)
    return x,y


@lru_cache(512)
def execute(serial,words):
    return g.read(json.loads(serial),[list(w) for w in words])


def immutable(x):
    return tuple(tuple(w) for w in x)


def evaluate(model,x,q):
    return (execute(wire(model),immutable(x)),execute(wire(model),q))


def refit(raw,y):
    penalties=[sum((b^f)!=v for b,v in zip(raw[:len(y)],y,strict=True)) for f in range(2)]
    return penalties.index(min(penalties)),penalties


def material(gid,k,tape):
    goals=tuple(bound.goals(gid))
    check(immutable(p.fresh(gid))==goals,'goal streams')
    a,d,flip=bound.policy(gid)
    flag=int(k=='invert') if k in g.KINDS[:2] else flip
    def labels(kind,words):
        return [bound.raw(kind,a,d,w)^flag for w in words]
    x,y=tape
    ref,head=p.source(gid)[k]
    check(head==flag and labels(k,x)==y,'signed purchases')
    observed,query=evaluate(ref,x,goals)
    truth=labels(k,goals)
    check([r^flag for r in observed]==y and [r^flag for r in query]==truth,'reference semantics')
    focus=[]
    if k in g.KINDS[3:]:
        other='latch' if k=='recheck' else 'recheck'
        focus=[i for i,(u,v) in enumerate(zip(truth,labels(other,goals))) if u!=v]
    return goals,truth,focus,ref,head


def deploy(x,y,locks,fixture,fits):
    goals,truth,focus,ref,flag=fixture
    result={n:dict(lock=sha(locks),truth=sha(truth),split=len(focus),scores={}) for n in (16,32)}
    check(set(locks)=={'16','32'},'lock deadlines')
    widths=Counter()
    for text,lock in locks.items():
        m=int(text)
        key=sha([x[:m],y[:m]])
        check(lock['prefix']==key and fits.setdefault(key,sha(lock))==sha(lock),'pre-grade lock')
        check(set(lock['graphs'])==set(g.ARMS),'graph coverage')
        for name,entry in lock['graphs'].items():
            model=entry['model']
            compiled=p.machine(wire(model))[2]
            check(wire(entry)==wire(dict(model=model,**compiled)),'graph identity')
            if name in g.ARMS[:2]:
                expected=g.ROUTE if name=='direct' and y[0]!=y[1] else p.LINEAR
                check(model==expected,'initial graph')
            raw,q=evaluate(model,x,goals)
            for n in sorted({m,32}):
                sign,loss=refit(raw,y[:n])
                if n==m and name in g.ARMS[2:]:
                    check(not loss[sign] and lock['stats'][name]['sign']==sign,'self-fit')
                choices=[z^sign for z in q]
                hits=[int(v==z) for v,z in zip(choices,truth,strict=True)]
                width=g.resolution(wire(model),sign,wire(ref),flag)
                widths[width]+=1
                check((width or all(hits)) and (width in (1,2,4) or loss[sign]==0),
                      'witness and deployment')
                result[n]['scores'][name+'-'+text]=dict(
                    sha=compiled['sha'],sign=sign,paid=loss,answers=choices,hits=sum(hits),
                    parts=[sum(hits[i:i+64]) for i in range(0,256,64)],
                    focus=sum(hits[i] for i in focus),short=width in (0,6),full=not width,
                    mode=model[0]==ref[0],approve=model[1]==ref[1],renew=model[2]==ref[2])
    return result,widths


def check_grade(prediction,record):
    check(wire(prediction)==wire(record),'reconstructed grade')


def collisions(cases):
    counts={}
    for n in (16,32):
        partitions=defaultdict(list)
        for x,y,q,t in cases.values():
            partitions[x[:n],y[:n]].append((q,t))
        counts[str(n)]=dict(classes=len(partitions),
                            lower=sum(bound.lower(rows) for rows in partitions.values()),
                            template=[0]*4,pairs=0)
    profile=[]
    for gid in range(16):
        x,y,words,truth=cases[gid,'latch']
        u,v,other,values=cases[gid,'recheck']
        check(other==words,'twin inputs')
        delta=[a!=b for a,b in zip(truth,values)]
        check(len(delta)==256 and sum(delta)<=128,'lower branch')
        first=None
        for i in range(32):
            check(x[i]==u[i],'same-prefix action mismatch')
            if y[i]!=v[i]:
                first=i+1
                break
        profile.append([sum(delta),first])
        for n in (16,32):
            if first is None or first>n:
                z=counts[str(n)]
                z['pairs']+=1
                for j in range(4):
                    z['template'][j]+=sum(delta[j*64:j*64+64])
    for v in counts.values():
        check(v['lower']==sum(v['template']),'additional constraints')
    return dict(twins=profile,**counts)


def run(root):
    source=stamp(root)
    decisions,fits={},{}
    marks=[]
    total=0
    report={}
    for b in BUYERS:
        cases={}
        scores=defaultdict(lambda:[0]*len(g.KINDS))
        widths=Counter()
        bills={n:Counter() for n in (16,32)}
        changes=Counter()
        for gid in range(16):
            for j,k in enumerate(g.KINDS):
                file=f'{gid}-{k}.json'
                data,bill=g.load(root/'buy'/b/file)
                check(len(bill['inference_ns'])==30,'inference accounting')
                x,y=transcript(b,data['tape'],decisions)
                facts=material(gid,k,(x,y))
                cases[gid,k]=immutable(x),tuple(y),facts[0],facts[1]
                pred,seps=deploy(x,y,data['locks'],facts,fits)
                widths.update(seps)
                marks.append([b,gid,k,sha(data),sha(pred[16]),sha(pred[32])])
                for n in (16,32):
                    bills[n].update(p.charges(x[:n]))
                    check_grade(pred[n],g.load(root/str(n)/b/file)[0])
                    for label,summary in pred[n]['scores'].items():
                        total+=1
                        for what in ('hits','focus','short','full'):
                            scores[f'{n}/{label}/{what}'][j]+=summary[what]
                        if n==32 and label.endswith('-16'):
                            changes[label]+=int(summary['sign']!=pred[16]['scores'][label]['sign'])
        report[b]=dict(collisions=collisions(cases),widths=widths,scores=dict(scores),
                       sign_changes=changes,bills=bills)
    check(len(marks)==160 and total==1920,'grade count')
    return dict(source=source,content=sha(marks),tapes=len(marks),deployments=total,
                prefixes=len(fits),decisions=len(decisions),order=g.KINDS,buyers=report)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
