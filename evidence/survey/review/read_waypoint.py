"""Read back all released waypoint programs and scores without training."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
if __package__:
    from . import survey_math as a,read_survey as u,read_deploy as d
    from . import waypoint_math as w,waypoint_forward as f
else:
    import survey_math as a,read_survey as u,read_deploy as d
    import waypoint_math as w,waypoint_forward as f

ARMS=tuple(f.MODELS)+('uniform','prior','fill','score','first')


def hashes(root):
    seals={}
    for mode in ('live','scramble'):
        data=json.loads(gzip.decompress((root/f'training-{mode}.json.gz').read_bytes()))
        a.check([(r['group'],r['kind']) for r in data]==[(i,mode) for i in range(8)],'training groups')
        for row in data:
            for m,(kind,n) in f.MODELS.items():
                if mode==kind:
                    seals[row['group'],m]=row['hashes'][str(n)]
    return seals


def total(*bills):
    for v in bills:
        u.cost(v)
    return dict(cpu=sum(b['cpu'] for b in bills),wall=sum(b['wall'] for b in bills),
                kib=max(b['kib'] for b in bills))


def selection(tape,stage,n,counts,hashes,weights):
    group=tape['g']-452400
    x=tape['x'][:n]
    y=tape['y'][:n]
    info=stage['log'][str(n)]
    a.check(info['prefix']==a.sha([x,y]),'lock')
    u.cost(info['full'])
    common=info['common']
    u.cost(common)
    simple=u.compact(x,np.abs(y))
    if simple:
        a.check(info['control']==simple[0] and set(info)=={'control','common','prefix','full'},'control')
        counts['compact']+=1
        return {m:(simple[0],common) for m in ARMS}
    counts['enumerated']+=1
    entries=info['candidates']
    labels,unique,ids,prior=f.assignments(info,x,y,counts)
    lowest=min(range(len(entries)),key=lambda j:entries[j]['energy'])
    rng=np.random.default_rng(237883+n)
    other=int(rng.integers(len(entries)))
    fill=rng.integers(2,size=labels.shape)
    fill[labels!=0]=labels[labels!=0]>0
    base=info['base']
    values={'prior':(lowest,prior),'uniform':(other,fill)}
    fees={m:total(common,base) for m in values}
    a.check(set(info['net'])==set(f.MODELS),'network membership')
    for m,net in info['net'].items():
        values[m]=f.network(net,group,m,n,labels,unique,ids,hashes,weights)
        fees[m]=total(common,net['load'],net['cost'])
        counts['networks']+=1
        counts['neural_grids']+=net['evaluated']
        counts['top_tie_'+m]+=int(net['loss'].count(min(net['loss']))>1)
    i,live=values['live']
    values.update(fill=(lowest,live),score=(i,prior),first=(0,live))
    counts['live_prior_different']+=int(i!=lowest)
    counts['live_first_different']+=int(i!=0)
    for m in ('fill','score','first'):
        v=info['net']['live']
        fees[m]=total(common,v['load'],v['cost'],base)
    a.check(info['choices']=={m:v[0] for m,v in values.items()},'nominations')
    out={}
    for m,(j,field) in values.items():
        spec=dict(kind='program',field=field[j].astype(int).tolist(),code=entries[j]['code'])
        out[m]=(spec,fees[m])
    return out


def check_bytes(arm,spec,fee):
    raw=w.encode(spec)
    a.check(spec==arm['spec'] and raw==arm['raw'].encode() and arm['sha']==a.sha(raw),'payload')
    obj=json.loads(raw)
    n=len(obj['nodes'])
    units=n+sum(len(node[2]) for node in obj['nodes'] if node[0]=='gather')
    size=(n,len(obj['initial']),units)
    a.check(size==(arm['nodes'],arm['cells'],arm['units']) and n<=256 and size[1]<=32 and units<=65536,
            'D01 limits')
    a.check(fee==arm['fit'] and total(fee,arm['emission'])==arm['cost'],'bill')
    return u.cost(arm['cost'],5)


def stable(stage):
    # Rebuild the portable identity by excising machine-dependent resource readings.
    logs={}
    for n,z in stage['log'].items():
        clean={k:z[k] for k in ('candidates','choices','prefix','control','sharing') if k in z}
        clean['net']={m:{k:v[k] for k in ('loss','logits','evaluated','fill','hash')}
                      for m,v in z.get('net',{}).items()}
        logs[n]=clean
    return a.sha([stage['sha'],logs,{m:v['sha'] for m,v in stage['arms'].items()}])


def verify(tape,stage,grade,goal,counts,totals,seals,weights,replay):
    a.check(stage['sha']==grade['sha']==tape['sha']==a.sha([tape['x'],tape['y']]),'history')
    a.check(tape['prices']=={str(n):a.fees(n) for n in (16,32)},'fees')
    names={m+suffix for m in ARMS for suffix in ('','-cold')}
    a.check(names==set(stage['arms'])==set(grade['arms']) and set(stage['log'])=={'16','32'},'coverage')
    if replay is not None:
        a.check(replay['seal']==stable(stage) and replay['actions']==0 and replay['sha']==stage['sha'],'playback')
        u.cost(replay['cost'])
    # Build every nomination before reading the held targets.
    choices={n:selection(tape,stage,n,counts,seals,weights) for n in (16,32)}
    target=np.asarray(goal['y'])
    truth,sign=a.source(tape['g'],tape['k'])
    k=truth['kind']
    cache={}
    for m,arm in stage['arms'].items():
        prefix=32 if m.endswith('-cold') else 16
        spec,bill=choices[prefix][m.removesuffix('-cold')]
        ok=check_bytes(arm,spec,bill) and u.cost(tape['cost'],10)
        counts['artifacts']+=1
        counts['eligible']+=ok
        lock=arm['sha']
        if lock not in cache:
            pair=[]
            for paths in (tape['x'],goal['x']):
                out=w.execute(spec,arm['raw'],paths)
                a.check(np.array_equal(out,w.simulate(spec,paths)),'VM outputs')
                pair.append(out)
            cache[lock]=pair
        tr,z=cache[lock]
        a.check(np.array_equal(tr[:prefix]*sign,tape['y'][:prefix]),'paid consistency')
        right=tuple(spec['code'])==w.TARGET.get(k) if 'code' in spec else spec['kind']==k
        wrong=None
        if 'field' in truth and 'field' in spec:
            misses=int(np.count_nonzero(np.asarray(spec['field'])!=truth['field']))
            wrong=min(misses,576-misses)
        caps=(16,32) if prefix==16 else (32,)
        a.check(set(grade['arms'][m])==set(map(str,caps)),'budgets')
        for n in caps:
            row=grade['arms'][m][str(n)]
            u.cost(row['cost'])
            metrics=d.metric(tr[:n],z,tape['y'][:n],target,ok)
            expected=dict(metrics,artifact=lock,cost=row['cost'],wrong=wrong,law=right)
            a.check(a.canonical(row)==a.canonical(expected) and row['head']==sign,'released grade')
            counts['readouts']+=1
            bucket=totals[tape['k']][m+'/'+str(n)]
            bucket.update(hits=row['hits'],law=int(right),whole=row['whole'],iid=row['iid'],
                          persistence=row['persistence'],paid_wrong=row['paid_wrong'],
                          diverged=int(row['paid_wrong']==0 and row['hits']<3072 and ok))
    counts['unique_within_case']+=len(cache)
    a.check(set(cache)==set(grade['execution']),'execution')
    for fee in grade['execution'].values():
        u.cost(fee)


def read(root,b,goals,seals,weights):
    counts=Counter()
    totals=defaultdict(lambda:defaultdict(Counter))
    fits=u.archive(root,'learn-'+b)
    grades=u.archive(root,'grade-learn-'+b)
    tapes=u.archive(root,'tapes-'+b)
    repeats=u.archive(root,'learn-again-rival') if b=='rival' else [None]*len(tapes)
    for t,s,g,y,r in zip(tapes,fits,grades,goals,repeats,strict=True):
        verify(t,s,g,y,counts,totals,seals,weights,r)
    out={k:{m:[v['hits'],v['law'],v['paid_wrong']] for m,v in totals[k].items()}
         for k in ('Lag','Run')}
    return dict(counts=counts,programs=a.sha(fits),grades=a.sha(grades),
                replay=a.sha(repeats) if b=='rival' else None,sha_totals=a.sha(totals),structural=out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--weights',type=Path,help='Replay forward from checkpoint root')
    parser.add_argument('--buyers',nargs='+',choices=u.BUYERS,default=u.BUYERS)
    args=parser.parse_args()
    if args.weights:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    goals=u.read_goals(args.root)
    seals=hashes(args.root)
    result={b:read(args.root,b,goals,seals,args.weights) for b in args.buyers}
    print(a.canonical(dict(codes=len(w.CODES),classes=list(map(len,w.GROUPS)),
                           recurrent_rounds=w.DEPTH,forward=args.weights is not None,panels=result)).decode())
