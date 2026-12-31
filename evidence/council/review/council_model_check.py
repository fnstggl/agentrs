"""Receipt checks and model readback. No optimizer calls or parameter updates."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math
import numpy as np
import torch
from council import network

if __package__:
    from . import council_numpy as own
else:
    import council_numpy as own
p,check=own.p,own.p.check
VARIANTS={'start':0,'short':100,'trained':1000,'shuffle':1000}


def initial(h):
    # Default affine initialization and GRUCell use symmetric uniform
    # ranges. Reconstruct draws directly without a model constructor.
    gen=torch.Generator().manual_seed(824000+h)
    result={}
    def draw(key,shape,d):
        result[key]=torch.empty(shape,dtype=torch.float32).uniform_(-1/math.sqrt(d),
                1/math.sqrt(d),generator=gen).tolist()
    def layer(name,inputs,outputs):
        draw(name+'.weight',(outputs,inputs),inputs)
        draw(name+'.bias',(outputs,),inputs)
    layer('embed',14,16)
    layer('address',16,2)
    for tag,shape in (('weight_ih',(48,48)),('weight_hh',(48,16)),
                      ('bias_ih',(48,)),('bias_hh',(48,))):
        draw('cell.'+tag,shape,16)
    for name in ('duel','route'):
        layer(name+'.0',48,16)
        layer(name+'.2',16,1)
    return result


def verify_clock(h,name,work,counts):
    n=VARIANTS[name]
    if not n:
        check(work=={},'untrained work')
        return []
    check(len(work['epochs'])==12,'epochs')
    assign=torch.arange(n)
    if name=='shuffle':
        assign=torch.randperm(n,generator=torch.Generator().manual_seed(851000+h))
    check(work['shuffle']==p.digest(assign.tolist()),'assignment')
    fixed=[i for i,owner in enumerate(assign.tolist()) if owner==i] if name=='shuffle' else []
    gen=torch.Generator().manual_seed(841000+h)
    for e,row in enumerate(work['epochs']):
        order=torch.randperm(n,generator=gen).tolist()
        length=[3]*n if e%2 else torch.randint(4,(n,),generator=gen).tolist()
        frames=sum(own.SIZES[v] for v in length)
        steps=(n+31)//32
        check(row['epoch']==e and row['steps']==steps and row['prefixes']==frames and
                row['order']==p.digest([order,length]),'training schedule')
        check(len(row['means'])==3 and all(math.isfinite(v) and v>=0 for v in row['means']),
              'epoch metrics')
        counts.update(dict(steps=steps,prefix_words=frames,examples=n))
    return fixed


def observations(rows):
    x,y=zip(*rows)
    pack=own.features(rows)
    for j,n in enumerate(own.SIZES):
        original=network.counts([a[:n] for a in x],[b[:n] for b in y],13)
        check(np.array_equal(pack[j],original.numpy()),'directed feature channels')
    pair,label,route=own.targets(rows)
    for a,b in zip((pair,label,route),network.tests(x,y),strict=True):
        check(np.array_equal(a.astype(b.numpy().dtype),b.numpy()),'target selection')
    return pack[-1,1000:],pair[1000:],label[1000:],route[1000:]


def deviation(u,v):
    a=np.asarray(u)
    b=np.asarray(v)
    check(a.shape==b.shape,'tensor shape')
    d=float(np.max(np.abs(a-b)))
    check(math.isfinite(d),'finite values')
    return d


def validation(theta,score,valid):
    x,pair,label,clock=valid
    # Only this reference side uses the submitted module and autograd.
    model=network.load(theta)
    a,b,c,d=(torch.as_tensor(v,dtype=t) for v,t in
             zip(valid,(torch.float32,torch.int64,torch.float32,torch.float32),strict=True))
    with torch.no_grad():
        edge,mode=model(a)
    check(p.digest(edge.numpy().tobytes()+mode.numpy().tobytes())==score['raw'],'raw predictions')
    ref=edge[torch.arange(len(x))[:,None],b[:,:,0],b[:,:,1]].tolist()
    check(ref==score['tested'] and mode.tolist()==score['route'],'sampled raw values')
    loss1,loss2=network.losses(model,a,b,c,d)
    (loss1+.2*loss2).backward()
    result=own.evaluate(theta,*valid,gradient=True)
    differences=dict(scores=max(abs(score[k]-v) for k,v in result['scores'].items()),
          logits=deviation(result['logits'],edge.numpy()),tested=deviation(result['tested'],score['tested']),
          route=deviation(result['route'],score['route']))
    back=result['grad']
    differences['grad']=max(deviation(back[k],value.grad.numpy()) for k,value in model.named_parameters())
    check(max(differences.values())<2.e-5,('readback',differences))
    check(deviation(result['logits'],-own.swap(result['logits']))==0,'antisymmetry')
    check(deviation(result['attention'].sum(axis=2),np.ones((len(x),13,2)))<1.e-12,'attention')
    return differences,result['scores']


def local_match(cache,h,row):
    folder=cache/'theta'/str(h)
    prep=[json.loads(path.read_bytes()) for path in sorted(folder.glob('prep-*.json'))]
    check(row['prep']==prep,'preparation meters')
    for item in row['models']:
        check((folder/(item['variant']+'.json')).read_bytes()==p.canonical(item),'state record')


def readback(folder,cache=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=p.archive(folder/'practice.json.gz')
    groups=p.archive(folder/'theta.json.gz')
    check([d['h'] for d in groups]==list(range(8)),'history membership')
    generated=iter(p.verified(data))
    meters=[]
    worst=Counter()
    clocks={t:Counter() for t in VARIANTS}
    scores={t:[] for t in VARIANTS}
    aligned=[]
    for h,row in enumerate(groups):
        a,part,train,_=next(generated)
        b,part2,val,_=next(generated)
        check((a,part,b,part2)==(h,'train',h,'validate'),'held split')
        valid=observations(train+val)
        if cache is not None:
            local_match(cache,h,row)
        check(len(row['prep'])>=1,'prep')
        meters.extend(row['prep'])
        check([r['variant'] for r in row['models']]==list(VARIANTS),'treatment order')
        base=initial(h)
        for item in row['models']:
            name=item['variant']
            theta=item['theta']
            check(item['h']==h and item['n']==VARIANTS[name],'practice dose')
            check(set(theta)==set(base) and all(np.shape(theta[k])==np.shape(v) for k,v in base.items()),
                  'architecture')
            check(sum(np.size(t) for t in theta.values())==5044,'parameter count')
            raw=p.canonical(theta)
            check(item['bytes']==len(raw) and item['sha']==p.digest(raw),'tensor digest')
            check((name=='start')==(base==theta),'initialization')
            fixed=verify_clock(h,name,item['work'],clocks[name])
            if name=='shuffle':
                aligned.append(fixed)
            meters.extend(item[k] for k in ('init','cost','judge'))
            delta,result=validation(theta,item['score'],valid)
            scores[name].append(result)
            for k,v in delta.items():
                worst[k]=max(worst[k],v)
    for cost in meters:
        p.meter(cost)
    counts={name:{kind:math.fsum(v[kind] for v in values)/8 for kind in values[0]}
            for name,values in scores.items()}
    return dict(theta=p.digest(groups),practice=p.digest(data),episodes=8512,prefix_views=34048,
                clocks=clocks,fixed_points=aligned,validation_cases=2048,models=32,
                ledger={k:[v['joint'] for v in t] for k,t in scores.items()},
                means=counts,max_absolute=worst,meters=dict(cpu=math.fsum(v['cpu'] for v in meters),
                    wall=math.fsum(v['wall'] for v in meters),peak_kib=max(v['kib'] for v in meters)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path('council'))
    parser.add_argument('--cache',type=Path)
    args=parser.parse_args()
    print(p.canonical(readback(args.source,args.cache)).decode())
