"""Signed span editor training. Manual derivatives and Adam state for public value arrays."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np
import torch


def check(condition,what):
    if not condition:
        raise ValueError(str(what))


def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def seal(v):
    return sha256(v).hexdigest()


def read(root,name):
    data=gzip.decompress((root/(name+'.json.gz')).read_bytes())
    records=json.loads(data)
    check(canonical(records)==data and len(records)==8,name)
    return records


def fee(cost):
    check(set(cost)=={'cpu','kib','wall'} and
          all(math.isfinite(v) and v>=0 for v in cost.values()) and cost['kib']>0,'clock')


def batch(path,h,b,v,p):
    check(p['h']==h and p['b']==b and p['n']==100 and p['sha']==v['history'],'practice')
    with np.load(path/'values'/str(h)/(str(b)+'.npz'),allow_pickle=False) as file:
        record=json.loads(file['record'].item())
        d={k:file[k] for k in file.files if k!='record'}
    shapes={'features':('float32',(80,)),'rows':('int64',(2,)),'loss':('int32',(3,)),
            'edits':('int64',(3,3)),'coverage':('int32',(2,))}
    check(set(d)==set(shapes),'schema')
    for k,(dt,shape) in shapes.items():
        n=100 if k=='coverage' else len(d['features'])
        check(d[k].dtype==dt and d[k].shape==(n,*shape),k)
    check(record['h']==h and record['b']==b and
          record['seals']=={k:seal(value.tobytes()) for k,value in d.items()},'arrays')
    fee(record['cost'])
    fee(v['cost'])
    fee(p['cost'])
    # Regenerations can have different process and wall measurements.
    expected=dict(record,cost=v['cost'],sizes=d['coverage'].tolist(),
                  outcomes=d['loss'].sum(axis=0).tolist(),
                  kept=(d['edits'][:,:,0]<0).sum(axis=0).tolist())
    check(v==expected,'value report')
    a,n=d['coverage'].T
    check((a>=1).all() and np.array_equal(n,np.minimum(24,a)) and n.sum()==len(d['features']),'coverage')
    check(np.isfinite(d['features']).all() and np.min(d['loss'])>=0 and np.max(d['loss'])<=128,'values')
    return d


def initialize(h):
    gen=torch.Generator().manual_seed(528900+h)
    params=[]
    for width,units in [(80,64),(64,64),(64,3)]:
        bound=1/math.sqrt(width)
        params.extend(torch.empty(size).uniform_(-bound,bound,generator=gen)
                      for size in ((units,width),(units,)))
    return params


def tensors(d,displaced):
    y=d['loss']
    if displaced:
        # The source of element z is z-1 modulo this processor's flattened slate.
        lengths=d['coverage'][:,1]*3
        starts=np.cumsum(lengths)-lengths
        take=np.arange(y.size)-1
        take[starts]=starts+lengths-1
        y=y.ravel()[take].reshape(-1,3)
    return torch.from_numpy(d['features']*8),torch.from_numpy(y.astype('float32')/16)


def forward(params,x):
    layer=[x]
    before=[]
    for left,bias in zip(params[::2],params[1::2],strict=True):
        affine=torch.addmm(bias,layer[-1],left.T)
        before.append(affine)
        layer.append(torch.nn.functional.silu(affine) if len(before)<3 else affine)
    return layer,before


def backward(params,x,y):
    activations,z=forward(params,x)
    residual=activations[-1]-y
    loss=torch.mean(residual.square())
    delta=residual*(2/residual.numel())
    gradients=[]
    for k in (2,1,0):
        if k<2:
            delta=torch.ops.aten.silu_backward(delta,z[k])
        gradients[0:0]=[delta.T@activations[k],delta.sum(dim=0)]
        if k:
            delta=delta@params[2*k]
    norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients]))
    check(torch.isfinite(norm),'gradient')
    return loss.item(),norm.item(),gradients


def step(params,moments,time,gradients,norm):
    coefficient=min(1.,2/(norm+1e-6))
    alpha=.0025/(1-.9**time)
    beta=math.sqrt(1-.999**time)
    for w,(m,v),derivative in zip(params,moments,gradients,strict=True):
        g=derivative*coefficient
        m.lerp_(g,1-.9)
        v.mul_(.999).addcmul_(g,g,value=1-.999)
        w.addcdiv_(m,torch.sqrt(v)/beta+1e-8,value=-alpha)


def arrays(params):
    return {f'{(i//2)*2}.'+('bias' if i%2 else 'weight'):w.numpy() for i,w in enumerate(params)}


def checkpoint(params):
    a=arrays(params)
    return seal(b''.join(k.encode()+a[k].tobytes() for k in sorted(a)))


def verify_weights(params,path):
    with np.load(path,allow_pickle=False) as w:
        v=arrays(params)
        check(set(w.files)==set(v) and all(w[k].dtype==u.dtype and
              np.array_equal(w[k],u) for k,u in v.items()),'local weights')


def validate(params,d):
    x,_=tensors(d,False)
    score=forward(params,x)[0][-1].numpy()*16
    scores=seal(score.tobytes())
    mse=float(np.mean(np.square(score.astype('float64')-d['loss'])))
    end=0
    metrics=[]
    for length in d['coverage'][:,1]:
        s=slice(end,end+int(length))
        end=s.stop
        future=d['loss'][s].ravel()
        pred=score[s].ravel()
        observed=d['edits'][s,:,1].ravel()
        j=int(np.flatnonzero(pred==np.min(pred))[0])
        q=int(np.flatnonzero(observed==np.min(observed))[0])
        metrics.append([j,q,int(future[j]),int(future[q]),float(future.mean()),
                        int(future.min()),float(pred[j])])
    return dict(rows=metrics,mse=mse,scores=scores,sha=checkpoint(params))


def double_check(params,x,y,gradients):
    # Separate double precision path with explicit logistic derivatives.
    matrices=[p.numpy().astype('float64') for p in params]
    t=x.numpy().astype('float64')
    slopes=[]
    states=[t]
    for w,b in zip(matrices[::2],matrices[1::2],strict=True):
        t=t@w.T+b
        if len(states)<3:
            sigma=1/(1+np.exp(-t))
            slopes.append(sigma*(1+t*(1-sigma)))
            t=t*sigma
        states.append(t)
    v=2*(t-y.numpy())/t.size
    errs=[]
    for layer in [2,1,0]:
        dw=v.T@states[layer]
        db=v.sum(axis=0)
        errs.extend([np.abs(dw-gradients[2*layer].numpy()).max(),
                     np.abs(db-gradients[2*layer+1].numpy()).max()])
        if layer:
            v=(v@matrices[2*layer])*slopes[layer-1]
    return float(max(errs))


def run_history(c,h,kind,log,vals,inputs,weights,checks):
    params=initialize(h)
    moments=[(torch.zeros_like(v),torch.zeros_like(v)) for v in params]
    g=torch.Generator().manual_seed(537100+h)
    check(log['h']==h and log['arm']==kind and len(log['logs'])==10 and
          set(log['ratings'])=={'0','100','1000'},'history')
    fee(log['all'])
    check(all(sum(b['cost'][k] for b in log['logs'])<=log['all'][k] for k in ('cpu','wall'))
          and max(b['cost']['kib'] for b in log['logs'])<=log['all']['kib'],'envelope')
    if weights:
        local=json.loads((c/'learn'/f'{h}-{kind}.json').read_bytes())
        check(local['ratings']==log['ratings'] and local['arm']==kind and local['h']==h
              and len(local['logs'])==10,'local ratings')
    for b in range(11):
        if b in (0,1,10):
            info=validate(params,inputs[10])
            check(info==log['ratings'][str(100*b)],('validation',h,kind,b))
            if weights:
                verify_weights(params,c/'learn'/f'{h}-{kind}-{b*100}.npz')
        if b==10:
            break
        index=0 if kind=='repeat' else b
        record=log['logs'][b]
        fee(record['cost'])
        check(record['block']==index and record['history']==vals[index]['history']
              and len(record['updates'])==24,'training data')
        if weights:
            check(dict(local['logs'][b],cost=record['cost'])==record,'local measurement')
        x,y=tensors(inputs[index],kind=='shift')
        for j in range(24):
            pick=torch.randint(0,len(x),(256,),generator=g)
            xb,yb=x[pick],y[pick]
            e,n,grad=backward(params,xb,yb)
            check(record['updates'][j]==[e,n],('gradient',h,kind,b,j))
            checks['updates']+=1
            checks['clipped']+=int(n>2-1e-6)
            checks['max_norm']=max(n,checks['max_norm'])
            if b in (0,9) and j in (0,23):
                dev=double_check(params,xb,yb,grad)
                check(dev<1e-6,'independent gradient')
                checks['double_batches']+=1
                checks['max_abs_double']=max(checks['max_abs_double'],dev)
            step(params,moments,b*24+j+1,grad,n)


def duplicate_features(h,data):
    train={t.tobytes() for d in data[:10] for t in d['features']}
    held=data[10]
    shared=np.array([t.tobytes() in train for t in held['features']])
    counts=np.add.reduceat(shared.astype(int),np.cumsum([0]+held['coverage'][:-1,1].tolist()))
    return dict(train_rows=sum(len(d['loss']) for d in data[:10]),train_unique=len(train),
                held_rows=len(shared),seen=int(shared.sum()),devices_seen=int((counts>0).sum()))


def report(models):
    out={}
    for mode in ('live','shift','repeat'):
        for step in ('0','100','1000'):
            ratings=[m[mode]['ratings'][step] for m in models]
            rows=np.array([r['rows'] for r in ratings])
            if mode=='live' and step=='1000':
                out['prefix_mean']=float(rows[:,:,3].mean())
                out['unweighted_slate_mean']=float(rows[:,:,4].mean())
                out['oracle_mean']=float(rows[:,:,5].mean())
            true=rows[:,:,2]
            out[mode+'_'+step]=dict(mean=float(true.mean()),
                mse=float(np.mean([v['mse'] for v in ratings])),
                group_totals=true.sum(axis=1).astype(int).tolist(),
                minimum=int(np.sum(true==rows[:,:,5])))
    y=np.array([m['live']['ratings']['1000']['rows'] for m in models])[:,:,2]
    comparisons={}
    for k,z in [('live_100',None),('repeat_1000',None),('shift_1000',None),('prefix',3)]:
        if z:
            other=np.array([m['live']['ratings']['1000']['rows'] for m in models])[:,:,z]
        else:
            arm,step=k.split('_')
            other=np.array([m[arm]['ratings'][step]['rows'] for m in models])[:,:,2]
        wins=lambda a,b:[int((a<b).sum()),int((a==b).sum()),int((a>b).sum())]
        comparisons[k]=dict(devices=wins(y,other),groups=wins(y.sum(1),other.sum(1)))
    out['live_1000_win_tie_loss']=comparisons
    return out


def run(base,cache,weights=True):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    practice,values,models=[read(base,s) for s in ('practice','values','learn')]
    checks=dict(updates=0,clipped=0,max_norm=0,double_batches=0,max_abs_double=0.)
    shares=[]
    seen=set()
    costs={}
    for h,model in enumerate(models):
        check(len(values[h])==len(practice[h])==11 and set(model)=={'live','shift','repeat'},'partition')
        records=values[h]
        data=[batch(cache,h,b,v,practice[h][b]) for b,v in enumerate(records)]
        shares.append(duplicate_features(h,data))
        for v in records:
            check(v['history'] not in seen,'duplicate history')
            seen.add(v['history'])
        for mode in ('live','shift','repeat'):
            run_history(cache,h,mode,model[mode],records,data,weights,checks)
            costs[mode]=costs.get(mode,0.)+model[mode]['all']['cpu']
        for mode in ('shift','repeat'):
            check(model[mode]['ratings']['0']==model['live']['ratings']['0'],'initial pairing')
        check(model['repeat']['ratings']['100']==model['live']['ratings']['100'],'paired first')
    return dict(replay=checks,blocks=len(seen),validation_devices=800,
                validation_rows=7200,parameter_sets=72,fit_cpu_seconds=costs,
                features={k:sum(s[k] for s in shares) for k in shares[0]},
                validation=report(models))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--cache',type=Path)
    p.add_argument('--hashes-only',action='store_true')
    args=p.parse_args()
    cache=args.cache or (args.root.parent/'work/.cache/marking')
    print(json.dumps(run(args.root,cache,not args.hashes_only),sort_keys=True,indent=2))
