"""Read-only independent reconstruction of delayed service streams."""
from collections import Counter
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch

from aliases.review import training_audit as a, reference as r
from aliases.review import verify_likelihood as l, verify_panel as p
from aliases.review import verify_projection as projection, verify_written as written
from lab.aliases import build

CHECKS=(4,8,16,32)
METHODS=('retain','memo','arithmetic','fresh')
WORK={'repeated':CHECKS,'last':(32,)}
check=r.check


def params(root,cache):
    digest=a.unpack(root,'train-true')[0]['checks']['3000']['hash']
    if cache:
        data=torch.load(cache/'true'/'3000.pt',weights_only=True,map_location='cpu')
        check(data['arm']=='true' and data['step']==3000,'writer snapshot')
        net=data['model']
    else:
        x=a.dataset(root,'practice')[0]
        net=a.initial()
        m=a.adam(net)
        for step in range(1,3001):
            a.step_update(net,m,x,step,'true')
    check(a.signature(net)==digest,'condition model')
    return net


def posterior(space,tape,verify=True):
    # Exact masses from sets of partitions with each possible mismatch count.
    x,y=tape['x'],tape['y']
    check(len(x)==len(y)==32 and x[:2]==p.v.OPEN and all(type(j) is int and j in (0,1)
          for j in y),'paid tape')
    if verify:
        check(tape['hash']==r.sha([x,y]) and len(tape['events'])==32,'tape commitment')
    err=[0,0]
    hist=[[space.full],[space.full]]
    out={}
    for i,(w,reply) in enumerate(zip(x,y,strict=True),1):
        r.encode(w,5)
        table=l.firing_table(w)
        bits=[space.fires(op[2]) for op in w if len(op)==3]
        check(len(bits)<=4,'copy limit in this archive')
        bins=[]
        for k in (0,1):
            err[k]+=table[k][0]^reply
            bins.append([(2-k)*l.N*15**h for h in (i-err[k],err[k])])
        for k in (0,1):
            wrong=l.predict(table[k+2],bits,space.full)^(space.full if reply else 0)
            old=hist[k]
            if not wrong:
                current=old+[0]
            elif wrong==space.full:
                current=[0]+old
            else:
                keep=space.full^wrong
                current=[(low&wrong)|(high&keep) for low,high in zip([0]+old,old+[0])]
            hist[k]=current
            freq=[h.bit_count() for h in current]
            check(sum(freq)==l.N,'partition count')
            bins.append([sum(t*15**e for e,t in enumerate(f)) for f in (freq[::-1],freq)])
        mass=list(map(sum,bins))
        if verify:
            info=tape['events'][i-1]
            check(info['mass']==mass and info['prefix']==r.sha([x[:i-1],y[:i-1],w]),'prefix mass')
        if i in CHECKS:
            kind=mass.index(max(mass))
            out[i]=(kind,int(bins[kind][1]>bins[kind][0]),mass,bins[kind])
    return out


def evidence(k,sign,x,y):
    values=[]
    if k>=2:
        for w,z in zip(x,y,strict=True):
            values.extend(projection.observe(k,sign,w,z))
    return values


def features(obs):
    if not obs:
        return torch.zeros(1,79,2)
    cols=torch.tensor(obs,dtype=torch.float32)
    matrix=torch.from_numpy(projection.DESIGN[cols[:,0].long().numpy()]).float()
    w=cols[:,2]
    weights=torch.stack([w,w*cols[:,1]],dim=0)
    state=torch.bmm(weights.unsqueeze(0),matrix.unsqueeze(0)).transpose(1,2)
    return state/torch.sqrt(w[None].sum(1).clamp_min(1.))


def decision(net,k,sign,x,y):
    mode=l.LAWS[k]
    rows=evidence(k,sign,x,y)
    if k<2:
        return rows,(k,b''),None,build(mode).dump().encode()
    inputs=features(rows)
    with torch.no_grad():
        coef=torch.round(a.forward(net,inputs)[0]*32).long().tolist()
    check(coef==projection.forward(inputs[0],net),'functional coefficients')
    graph=build(mode,weights=coef).dump().encode()
    return rows,(k,inputs.numpy().tobytes()),coef,graph


def decisions(net,space,tape,service,scores,emitted,ref):
    data=tape['data']
    x,y=data['x'],data['y']
    check(data['prices']=={str(n):r.price(x[:n]) for n in (16,32)},'prices')
    states=posterior(space,data)
    # The graded oracle has 128 hits. Its signed locked bits give the
    # already assessed target without exposing an editor or its hidden rule.
    oracle=scores['arms']['oracle']['16']
    check(oracle['hits']==128 and not oracle['fail'] and len(oracle['z'])==128,'reference outputs')
    target=[int(b)^oracle['head'] for b in oracle['z']]
    held=p.v.goals(tape['g'])
    items={}
    for n,z in zip(CHECKS,service['grades'],strict=True):
        k,sign,mass,signs=states[n]
        rows,key,coef,raw=decision(net,k,sign,x[:n],y[:n])
        mode=l.LAWS[k]
        check(z['n']==n and z['prices']==r.price(x[:n]),'grade prefix')
        result=z['result']
        bits,_,_,_=written.execute(mode,raw,coef,'intact',x[:n]+held)
        p.fitted(result,bits[:n],bits[n:],y[:n],target,r.sha(raw),False)
        if n>=16:
            locked=emitted['caps'][str(n)]
            check(locked['mode']==mode and locked['sign']==sign and locked['signs']==signs
                  and locked['masses']==mass and locked['raw']['live'].encode()==raw
                  and locked['prefix']==r.sha([x[:n],y[:n]]) and locked['values']==rows,
                  'live condition')
            if k>=2:
                check(locked['coeff']['live']==coef and locked['state']==features(rows)[0].tolist(),
                      'live activations')
            slot='16' if n==16 else 'cold'
            check(ref['arms']['live'][slot]==result,'graded lock')
        items[n]=(k,sign,rows,key,raw,result)
    return items


def valid(cost):
    check(set(cost)=={'cpu','wall','kib'} and not p.over(cost),'unusable clock or resource cap')
    return cost['cpu']


def check_run(s,tape,items,label,method):
    row=s['records'][label][method]
    repeated=WORK[label]
    x,y=tape['data']['x'],tape['data']['y']
    cache={}
    prior=None
    seen=0
    inputs=[]
    estimates=Counter()
    peak=Counter()
    exceptions=[]
    deadlines=[]
    cost=valid(row['setup'])
    direct=cost
    for n,entry in zip(repeated,row['deadlines'],strict=True):
        k,sign,values,key,raw,result=items[n]
        start=seen if method!='fresh' and prior==(k,sign) else 0
        incoming=evidence(k,sign,x[start:n],y[start:n])
        inputs=(inputs if start else [])+incoming
        check(values==inputs,'incremental evidence')
        hit=key in cache
        if hit:
            check(raw==cache[key],'cached graph bytes')
        if method=='retain':
            cache={key:raw}
        if method=='memo':
            cache[key]=raw
        added=n-start if k>=2 else 0
        stored=0 if method=='fresh' else len(r.canonical(inputs))+sum(
            len(addr[1])+1+len(code) for addr,code in cache.items())
        elapsed=valid(entry['cost'])
        spent=elapsed+sum(valid(z) for z in s['common'][seen:n])
        if not seen:
            spent+=valid(s['prior'])+cost
        expected=dict(n=n,added=added,hit=hit,writer_calls=int(k>=2 and not hit),
                      stored=stored,program=r.sha(raw),head=result['head'],bytes=len(raw),
                      paid=result['paid'],cost=entry['cost'],cpu=spent)
        check(r.canonical(expected)==r.canonical(entry),'service receipt')
        deadlines.append(spent)
        check(spent<=10 and sum(deadlines)<60,'deadline limit')
        changed=s['k'] in r.KINDS[3:]
        estimates.update(requests=1,stored_hits=int(hit),writer_calls=expected['writer_calls'],
                         neural_requests=int(k>=2),neural_hits=int(k>=2 and hit),
                         changed_stream_hits=int(hit and changed),added=added,
                         incremental_evidence=len(incoming),output_bytes=len(raw))
        if hit and (changed or k>=2):
            exceptions.append([s['g'],s['k'],n,l.LAWS[k]])
        peak['stored']=max(peak['stored'],stored)
        peak['decision_cpu']=max(peak['decision_cpu'],spent)
        peak['kib']=max(peak['kib'],entry['cost']['kib'])
        prior=(k,sign)
        seen=n
        direct+=elapsed
    total=sum(deadlines)
    common=valid(s['prior'])+sum(valid(m) for m in s['common'])
    check(abs(total-common-direct)<1.e-12,'cumulative cost')
    return dict(stats=estimates,peak=peak,exceptions=exceptions,deadlines=deadlines,
                total=total,common=common,exclusive=direct,service_only=direct-cost)


def summarize(records):
    result={}
    for key,rows in records.items():
        peak=Counter()
        stats=Counter()
        for v in rows:
            peak|=v['peak']
            stats.update(v['stats'])
        peak['stream_cpu']=max(v['total'] for v in rows)
        peak['stored']=max(v['peak']['stored'] for v in rows)
        result[key]=dict(stats=stats,peak=peak,exceptions=sum((v['exceptions'] for v in rows),[]),
                         cpu={k:sum(v[k] for v in rows) for k in ('total','common','exclusive','service_only')})
    comparisons={}
    for method in METHODS[1:]:
        out={}
        for part in ('total','exclusive'):
            reference=[v[part] for v in records[method]]
            actual=[v[part] for v in records['retain']]
            delta=[.9*b-a for a,b in zip(actual,reference,strict=True)]
            grouped=[sum(delta[j:j+5])/5 for j in range(0,40,5)]
            out[part]=dict(savings=sum(reference)-sum(actual),fraction=1-sum(actual)/sum(reference),
                           after_margin=grouped,mean=sum(grouped)/8,
                           positive=sum(z>0 for z in grouped))
        comparisons[method]=out
    return dict(methods=result,retain_vs=comparisons)


def run(root,cache=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net=params(root,cache)
    start=json.loads((root/'service-start.json').read_bytes())
    check(start['model']==a.signature(net) and start['weights']==sum(v.numel()*v.element_size()
          for v in net.values()),'writer setup')
    valid(start['cost'])
    space=l.Space()
    stages=('tapes','service','scores','emitted','written')
    archives={stage:p.read(root,stage,'delayed') for stage in stages}
    stats={k:{m:[] for m in METHODS} for k in WORK}
    counts={k:Counter() for k in CHECKS}
    contexts=[]
    bytes_expected=(4*4+2+2*4)*l.N+2*33*4
    observations=Counter()
    for ix,unit in enumerate(zip(*archives.values(),strict=True)):
        tape,s,_,_,_=unit
        check(s['order']==list(METHODS[ix%4:]+METHODS[:ix%4]) and len(s['common'])==32
              and s['buffers']==bytes_expected and math.isfinite(s['judging']) and s['judging']>=0,
              'startup or schedule')
        observations.update(r.price(tape['data']['x']))
        items=decisions(net,space,*unit)
        for n,(k,sign,rows,key,raw,grade) in items.items():
            contexts.append([ix,n,k,sign,r.sha(rows),r.sha(key[1]),r.sha(raw),grade['head']])
            counts[n].update([l.LAWS[k]])
        check(set(s['records'])==set(WORK),'workloads')
        for label in WORK:
            check(set(s['records'][label])==set(METHODS),'methods')
            for m in METHODS:
                stats[label][m].append(check_run(s,tape,items,label,m))
    analysis={label:summarize(records) for label,records in stats.items()}
    radius=120*math.sqrt(math.log(240)/16)
    check(all(v['total']['mean']-radius<=0 for arm in analysis.values()
              for v in arm['retain_vs'].values()),'positive margin needs review')
    return dict(archives={k:r.sha(v) for k,v in archives.items()},startup=start,buffers=bytes_expected,
                purchases=observations,decisions=r.sha(contexts),modes=counts,
                workloads=analysis,radius=radius,streams=len(archives['service']),
                judged_prefixes=len(contexts),judging=sum(v['judging'] for v in archives['service']))


if __name__=='__main__':
    print(r.canonical(run(*map(Path,sys.argv[1:]))).decode())
