"""Pressure service replay from recorded prefixes, independent of the service runner."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import log,sqrt
from pathlib import Path
from random import Random
import base64
import json
import lzma
import sys

import numpy as np
import torch

if __package__:
    from . import conditional_review as c
else:
    from rheology.review import conditional_review as c

d,r,f,n=c.d,c.r,c.d.f,c.n
check=d.check
MODES=('retained','memo','remove','fresh','sufficient','separate')
STREAMS={'multi':(4,8,16,32),'final':(32,)}
INDEX=list(product(d.GROUPS,r.KINDS))


def encode(v):
    return json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def token(word):
    return [25*(p-1)+x for x,p in word]


def service_rows():
    src=Path('rheology/service.xz.b64')
    raw=lzma.decompress(base64.b64decode(src.read_bytes().strip(),validate=True))
    rows=[json.loads(line) for line in raw.splitlines()]
    check([(row['group'],row['kind']) for row in rows]==INDEX,'service membership')
    return rows,sha256(raw).hexdigest()


@lru_cache(None)
def serialization(gains):
    # Recover exact byte count including decimal tables and constant spellings.
    nodes=[['input'],['constant',0],['constant',1]]
    out=1
    cells=0
    commands=[(j%25,1+j//25) for j in range(75)]
    ramp=[max(j-64,0) for j in range(128)]
    def emit(op,*args):
        nodes.append([op,*args])
        return len(nodes)-1
    for i,weight in gains:
        a,b,e=f.BASIS[i]
        if i==568:
            value=emit('gather',0,[x for x,p in commands])
        else:
            prev=emit('read',cells)
            if a:
                on=emit('gather',0,[int(x>=a+p*b) for x,p in commands])
                keep=emit('gather',0,[int(x>a-p*e) for x,p in commands])
                hold=emit('select',emit('compare',keep,2),prev,1)
                value=emit('select',emit('compare',on,2),2,hold)
            else:
                lo=emit('gather',0,[64+x-p*b for x,p in commands])
                hi=emit('gather',0,[64-x-p*e for x,p in commands])
                up=emit('gather',emit('combine',lo,emit('affine',prev,-1,0)),ramp)
                down=emit('gather',emit('combine',hi,prev),ramp)
                value=emit('combine',emit('combine',prev,up),emit('affine',down,-1,0))
            emit('write',cells,value)
            cells+=1
        out=emit('combine',out,emit('affine',value,weight,0))
    raw=encode(dict(initial=[0]*cells,nodes=nodes,out=out))
    stamp,num=r.assembly(gains)
    check(num==len(nodes) and sha256(raw).hexdigest()==stamp,'program bytes')
    return len(raw),num


@torch.inference_mode()
def advance(model,x,y,start,prior):
    # Reuse only the GRU summary. Both observation-space solves, mixture and
    # sparse projection still use the complete paid prefix on every request.
    X=torch.tensor(x[None,:,:568],dtype=torch.float32)
    v=torch.tensor(y[None],dtype=torch.float32)
    features=[v[:,start:]]
    for z in X[:,start:].split([468,100],dim=-1):
        m=z.mean(-1)
        err=m-v[:,start:]
        features.extend([m,z.var(-1,unbiased=False),abs(err),err.square()])
    seq=model.event(torch.stack(features,-1))
    _,hidden=model.encoder(seq,prior)
    code=model.summary(hidden[0])
    first,a=model.solve(X[:,:,:468],v,code)
    second,b=model.solve(X[:,:,468:],v,code)
    mix=model.mix(torch.cat([hidden[0],a,b],1)).sigmoid()
    total=torch.cat((mix*first,(1-mix)*second),1)[0].double().numpy()
    return np.append(total/total.sum(),0.),hidden


def sufficient(x,y,gram,old):
    A=x[:,:568]
    new=A[old:]
    pair=A[:old]@new.T
    size=len(x)
    updated=np.empty((size,size))
    updated[:old,:old]=gram
    updated[:old,old:]=pair
    updated[old:,:old]=pair.T
    updated[old:,old:]=new@new.T
    check(np.allclose(updated,A@A.T,atol=1.e-10,rtol=0),'Gram update')
    if np.max(abs(x[:,-1]-y))<=.000501:
        return updated,[[568,1.]]
    estimate=A.T@np.linalg.solve(updated+.01*np.eye(size),y)
    ranking=np.argsort(-estimate,kind='stable')[:16]
    return updated,r.solve(x,y,ranking,ridge=.001)


def batches(h):
    pool=r.goals(1200000+h)
    old={r.sha(w) for w in r.goals(h)}
    chosen={}
    seen=set()
    for i,nrows in enumerate(STREAMS['multi']):
        words=[pool[j+8*i+k] for j in (0,64) for k in range(8)]
        tags={r.sha(w) for w in words}
        check(len(tags)==16 and not tags&(old|seen),'fresh test words')
        seen|=tags
        chosen[nrows]=np.vstack((f.values(words[:8]),f.values(words[8:])))
    return chosen


def timeline(trace,nrows,prior,previous):
    check(trace['n']==nrows,'request size')
    baseline,wall=previous
    check(all(type(trace[k]) is int and trace[k]>0 for k in ('cpu','wall','solve')),'clock types')
    check(prior<=baseline<=trace['solve']<=trace['cpu'] and wall<trace['wall'],'cumulative clock')
    return trace['cpu'],trace['wall']


def method(report,name,points,paid,held,law,model,counters):
    dynamic=name not in ('sufficient','separate')
    expected_size=sum(p.numel()*p.element_size() for p in model.parameters()) if dynamic else 0
    check(report['prior']==expected_size and type(report['load']) is int and report['load']>0,
          'prior or loader')
    check(len(report['output'])==len(points),'request count')
    previous=(report['load'],0)
    summary=None
    memory={}
    seen=events=bill=0
    gram=np.empty((0,0))
    history=np.empty((0,569))
    probabilities={}
    for nrows,row in zip(points,report['output']):
        previous=timeline(row,nrows,report['load'],previous)
        tape=paid[:nrows]
        check(row['paid']==r.sha([[token(w),z] for w,z in tape]),'prefix digest')
        raw=f.values([w for w,z in tape])
        labels=[z for w,z in tape]
        check(labels==r.readings(law,raw).tolist(),'measurements')
        y=(np.array(labels)-labels[0])/(labels[1]-labels[0])
        first=0 if name=='fresh' else seen
        next_rows=raw[first:]/f.SCALE
        history=next_rows if not first else np.vstack([history,next_rows])
        check(np.array_equal(history,raw/f.SCALE),'retained rows')
        bill+=next_rows.size
        if name=='sufficient':
            gram,spec=sufficient(history,y,gram,seen)
            bill+=49*nrows
        elif name=='separate':
            spec=r.fit(history,y,None,'separate')
            bill+=196*nrows
        else:
            if name=='retained':
                p,summary=advance(model,history,y,seen,summary)
                events+=nrows-seen
            elif name=='memo':
                key=encode(tape[:seen])
                cached=memory.get(key)
                check(bool(seen)==(cached is not None),'prefix memo lookup')
                p,h=advance(model,history,y,seen,cached)
                memory={encode(tape):h}
                events+=nrows-seen
            else:
                p=n.estimate(model,history,y)
                events+=nrows
            probabilities[nrows]=p
            spec=c.project(history,y,p,'conditional')
            bill+=128*569+52*(nrows+128)
        seen=nrows
        stored=0 if name=='fresh' else history.nbytes
        if summary is not None:
            stored+=summary.numel()*summary.element_size()
        stored+=sum(len(k)+v.numel()*v.element_size() for k,v in memory.items())+gram.nbytes
        check(row['stored']==stored,'resident state')
        check(row['words']==bill and row['events']==events,'meter')
        prediction=r.output(spec,raw,held[nrows],labels)
        size,nodes=serialization(r.coefficients(spec))
        prediction[4]=nodes*(nrows*6+8*(10+14))
        check(prediction==row['output'],'calibration or deployment')
        check(row['encoded']==size+len(encode(prediction)),'encoded bytes')
        late=row['cpu']>2_000_000_000 or bill>10_000_000 or stored>1_000_000
        check(row['missed'] is late,'deadline')
        goals=r.readings(law,held[nrows])
        quality=0 if late else int((abs(goals-prediction[3])<=20).sum())
        check(row['correct']==quality,'quality')
        counters['requests']+=1
        counters['misses']+=int(late)
        counters['scored_predictions']+=16
        counters['steps']+=prediction[4]
    return probabilities


def verify(item,source,model,counters):
    h,k=item['group'],item['kind']
    check((h,k)==(source['group'],source['kind']) and item['paid']==r.sha(source['paid']),'source')
    check(item['peak']>0 and set(item['runs'])==set(STREAMS),'stream membership')
    expected=list(MODES)
    Random(84122+4*h+r.KINDS.index(k)).shuffle(expected)
    held=batches(h)
    law=r.device(h,k)
    for key,points in STREAMS.items():
        run=item['runs'][key]
        block=run['block']
        check(run['order']==expected and set(block)==set(MODES),'execution order')
        estimates={name:method(block[name],name,points,source['paid'],held,law,model,counters)
                   for name in MODES}
        for step,amount in enumerate(points):
            for other in ('memo','remove','fresh'):
                left=block['retained']['output'][step]['output']
                right=block[other]['output'][step]['output']
                counters['different_'+other]+=int(left!=right)
            check(np.array_equal(estimates['retained'][amount],estimates['memo'][amount]),
                  'recurrent memo')
            check(np.array_equal(estimates['remove'][amount],estimates['fresh'][amount]),'cold pair')
            delta=float(np.max(abs(estimates['retained'][amount]-estimates['fresh'][amount])))
            counters['different_mass']+=int(delta>0)
            counters['max_weight_difference']=max(counters['max_weight_difference'],delta)
    for mode in MODES:
        multi=item['runs']['multi']['block'][mode]['output'][-1]['output']
        final=item['runs']['final']['block'][mode]['output'][-1]['output']
        counters['multi_vs_final']+=int(multi!=final)


def quality_difference(counts):
    # Exploratory simultaneous bound for 25 quality contrasts, with a
    # conservative allowance for ten additional CPU comparisons.
    deltas=np.asarray(counts,dtype=float)/64
    alpha=.05/(4*35)
    width=sqrt(2*log(1/alpha)/len(counts))
    if not any(counts):
        width=min(width,1-alpha**(1/len(counts)))
    avg=float(deltas.mean())
    return dict(group_correct_difference=counts,mean=avg,
                low=max(-1.,avg-width),high=min(1.,avg+width))


def summarize(rows,stream):
    methods={}
    for mode in MODES:
        runs=[q['runs'][stream] for q in rows]
        data=[run['block'][mode] for run in runs]
        def collect(field,index=-1):
            return [r['output'][index][field] for r in data]
        def grouped(field,index=-1):
            return np.array(collect(field,index)).reshape(8,4).sum(1).tolist()
        by_time={}
        for j,deadline in enumerate(STREAMS[stream]):
            by_time[str(deadline)]={'counts':grouped('correct',j),
                    'total':sum(collect('correct',j)), 'stored':max(collect('stored',j)),
                    'per_case_events':max(collect('events',j)),
                    'per_case_words':max(collect('words',j)),
                    'cpu_ns':sum(collect('cpu',j)), 'wall_ns':sum(collect('wall',j))}
        methods[mode]=dict(group_cpu_ns=grouped('cpu'),group_wall_ns=grouped('wall'),
               requests=by_time,cpu_ns=sum(collect('cpu')),wall_ns=sum(collect('wall')),
               max_cpu=max(collect('cpu')),prior=data[0]['prior'],load_ns=sum(v['load'] for v in data),
               first=sum(v['order'][0]==mode for v in runs),
               total_encoded=sum(v['encoded'] for b in data for v in b['output']))
    base=methods['retained']
    comparisons={}
    for name in MODES[1:]:
        rival=methods[name]
        margins=[9*b-10*a for a,b in zip(base['group_cpu_ns'],rival['group_cpu_ns'])]
        levels={}
        for nrows,a in base['requests'].items():
            b=rival['requests'][nrows]
            levels[nrows]=quality_difference([x-y for x,y in zip(a['counts'],b['counts'])])
        comparisons[name]=dict(group_margin_tenths_ns=margins,met_ten_percent=sum(m>=0 for m in margins),
               cpu_saving=1-base['cpu_ns']/rival['cpu_ns'],wall_saving=1-base['wall_ns']/rival['wall_ns'],
               paired_quality=levels)
    return dict(methods=methods,comparison=comparisons)


def run(public=False):
    rows,raw_digest=service_rows()
    source,source_digest=d.archive('live')
    stats=Counter()
    for i,(item,record) in enumerate(zip(rows,source,strict=True)):
        if i%4==0:
            model=n.networks(item['group'],public=public)['live']
        verify(item,record,model,stats)
    return dict(inputs=[raw_digest,source_digest],checks=stats,
                streams={k:summarize(rows,k) for k in STREAMS})


if __name__=='__main__':
    check(sys.argv[1:] in ([],['--public']),'arguments')
    print(json.dumps(run(public='--public' in sys.argv),sort_keys=True))
