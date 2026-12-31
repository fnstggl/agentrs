"""Rebuild Seek decisions from the measured prefixes and independently score the curve."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
import numpy as np

from receiver.review import grade_check as gc
from receiver.review import pool_check as pc
from receiver.review.practice_check import digest,load,require,stamp,wire

POLICIES = ('flat','hundred','thousand','live','shuffled')
CAPS = (0,1,2,4,8,16,32)
COUNT = 2048


def choose(x,y,w):
    require(len(x)==len(y) in CAPS,'prefix size')
    if len(x)<2:
        require(x==gc.OPEN[:len(x)] and all(t in (0,1) for t in y),'commissioning')
        base = gc.p.LINEAR
    else:
        base,codes,observed = pc.sc.decode(x,y)
    if base is not None:
        return {a:base for a in POLICIES},{}
    groups,bill = pc.sc.membership(codes,observed)
    ranks,used = pc.ranks(19096350,COUNT,bill['count'])
    draws = pc.retrieve(groups,ranks)
    pc.compatible(draws,codes,observed)
    d = pc.distances(draws)
    bill.update(random_contexts=256,context_bits=COUNT*2048,fork_evaluations=COUNT*512,
                paid_check_steps=COUNT*len(codes),draws=COUNT,rng_calls=used)
    proposals = {}
    for a in POLICIES:
        risks = pc.utilities(draws,d,w,a)
        proposals[a] = pc.model(draws[int(np.argmin(risks))])
    return proposals,dict(stats=bill,samples=pc.fingerprint(draws),features=pc.fingerprint(d))


def rate(m,raw,y,truth):
    sign,loss = gc.rate(y,raw[:len(y)])
    pred = [z^sign for z in raw[-256:]]
    ok = [u==v for u,v in zip(pred,truth,strict=True)]
    item = dict(model=m,graph=pc.freeze(wire(m))['sha'],sign=sign,paid=loss,
                answers=digest(pred),hits=sum(ok))
    return item,pred


def path(hits):
    require(len(hits)==len(CAPS) and all(0<=n<=256 for n in hits),'hit profile')
    clear = [10*x>=9*256 for x in hits]
    j = next((i for i,v in enumerate(clear) if v),None)
    return (None,32,False) if j is None else (CAPS[j],CAPS[j],not all(clear[j:]))


def crosscheck(name,label,record,row,pred):
    out = record['scores'][label]
    for a,b in (('sha','graph'),('hits','hits'),('paid','paid'),('sign','sign')):
        require(wire(out[a])==wire(row[b]),'later score '+str((name,label,a)))
    require(wire(out['answers'])==wire(pred),'later predictions')


def verify(name,g,k,root,weights,seen,work,charges):
    full = load(root/'buy'/'seek'/name)[0]['tape']
    x,y = full['x'],full['y']
    require(len(x)==len(y)==32 and full['bill']==gc.p.charges(x),'full tape')
    early = load(root/'curve'/name)[0]
    decisions = load(root/'pool'/'seek'/name)[0]
    require(set(early)=={str(n) for n in CAPS[:5]},'early coverage')
    chosen = {}
    for n in CAPS:
        prefix = digest([x[:n],y[:n]])
        if prefix not in seen:
            seen[prefix] = choose(x[:n],y[:n],weights)
        chosen[n],meter = seen[prefix]
        bill = gc.p.charges(x[:n])
        charges[n].update(bill)
        if meter:
            stats = meter['stats']
            work[n].update({t:stats[t] for t in ('draws','rng_calls','paid_check_steps',
                                                    'context_bits','fork_evaluations','random_contexts')})
            work[n]['samples'] += 1
        else:
            work[n]['control'] += 1
        if n<16:
            packet = early[str(n)]
            require(set(packet)=={'charges','work','answers'} and set(packet['answers'])==set(POLICIES)
                    and wire(meter)==wire(packet['work']) and wire(bill)==wire(packet['charges']),
                    'early work '+str((name,n)))
        else:
            archived = decisions['draws'][str(n)]
            if meter:
                expected = dict(seed=19096350,models=meter['samples'],distances=meter['features'],bill=meter['stats'])
                require(wire(archived['2048'])==wire(expected),'later draws')
            else:
                require(archived=={},'control sampled')
            for a,m in chosen[n].items():
                entry = decisions['choices'][f'{a}-{n}']
                require(entry['prefix']==prefix and m==entry['pool'][0][1] and
                        entry['graph']==pc.freeze(wire(m)),'later commitment')
    # No fresh labels or reference graphs supplied to choose().
    questions = gc.p.fresh(g)
    programs = {}
    def raw(model):
        key = wire(model)
        if key not in programs:
            programs[key] = gc.read(model,x+questions)
        return programs[key]
    ref,head = gc.p.source(g)[k]
    expected = [z^head for z in raw(ref)]
    require(expected[:32]==y,'signed paid tape')
    truth = expected[32:]
    points = {a:[] for a in POLICIES}
    frozen = {}
    for n in CAPS:
        if n>=16:
            later = load(root/f'cold{n}'/'seek'/name)[0]
            require(later['prefix']==digest([x[:n],y[:n]]) and
                    later['source']==digest(decisions['choices']) and
                    later['truth']==digest(truth),'late grading lock')
        for a,m in chosen[n].items():
            row,pred = rate(m,raw(m),y[:n],truth)
            require(row['sign']==(head if n else 0) and min(row['paid'])==0,'fresh calibration')
            if n<16:
                require(wire(row)==wire(early[str(n)]['answers'][a]),'early grade '+str((name,a,n)))
            else:
                crosscheck(name,f'{a}-{n}',later,row,pred)
            points[a].append(row['hits'])
            if n==32:
                original = chosen[16][a]
                old,forecast = rate(original,raw(original),y,truth)
                crosscheck(name,f'{a}-16',later,old,forecast)
                frozen[a] = old['hits']
    return points,frozen


def run(root):
    weights = pc.policies(root)
    inputs = load(root/'pool'/'seek'/'key')
    require(inputs==dict(files=stamp(pc.SOURCES+pc.EXTRA),weights=weights,purchases=load(root/'buy'/'seek'/'key')),
            'pool provenance')
    lock = dict(files=stamp(('receiver/curve.py','receiver/curve.md')),prior=inputs)
    require(load(root/'curve'/'key')==lock,'source')
    wanted = {f'{g}-{k}.json' for g in range(16) for k in gc.KINDS}
    for folder in ('curve','pool/seek','buy/seek','cold16/seek','cold32/seek'):
        require({p.name for p in (root/folder).glob('*.json')}==wanted,'coverage '+folder)
    for n in (16,32):
        require(load(root/f'cold{n}/seek/key')==inputs,'terminal source')
    reports = json.loads(Path("receiver/marginal_report.json").read_bytes())["learning"]
    profiles = {}
    work = {n:Counter() for n in CAPS}
    charges = {n:Counter() for n in CAPS}
    seen,ordered = {},[]
    for k in gc.KINDS:
        bypolicy = defaultdict(list)
        for g in range(16):
            name = f'{g}-{k}.json'
            points,frozen = verify(name,g,k,root,weights,seen,work,charges)
            ordered.append([g,k,points,frozen,digest(load(root/'curve'/name)[0])])
            for a in POLICIES:
                bypolicy[a].append([points[a],frozen[a]])
        profiles[k] = {}
        for a,runs in bypolicy.items():
            locked = [fresh[:-1]+[end] for fresh,end in runs]
            rebuilt = [fresh for fresh,_ in runs]
            primary = [path(row) for row in locked]
            extra = [path(row) for row in rebuilt]
            def crossing(checks):
                return dict(first=[sum(v==cap for v,c,f in checks) for cap in (*CAPS,None)],
                            capped=sum(c for v,c,f in checks),falls=sum(f for v,c,f in checks))
            results = [dict(trajectory=trace,rebuild=renew[-1],first=trial[0],lost=trial[2])
                       for trace,renew,trial in zip(locked,rebuilt,primary,strict=True)]
            hits = [sum(col) for col in zip(*locked)]
            expected = dict(rows=results,correct=hits,reached=sum(v is not None for v,c,f in primary),
                            regressions=sum(f for v,c,f in primary),capped=sum(c for v,c,f in primary))
            given = reports[k+'/'+a]
            require(wire({s:given[s] for s in expected})==wire(expected),'learning report '+k+'/'+a)
            profiles[k][a] = dict(locked=dict(hits=hits,**crossing(primary)),
                                   rebuilt=dict(hits32=sum(z[-1] for z in rebuilt),**crossing(extra)))
    return dict(sources=digest(lock),records=digest(ordered),cases=len(ordered),caps=CAPS,
                distinct_prefixes=len(seen),charges=charges,work=work,profiles=profiles)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
