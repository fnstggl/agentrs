"""Rebuild the three scaled span editor histories from paid block commitments."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from marking.review import learn_read as lr

ARMS=('live','shift','repeat')
BLOCKS=(*range(10),*range(11,101))
check=lr.check


def extension(root):
    raw=gzip.decompress((root/'extension.json.gz').read_bytes())
    data=json.loads(raw)
    check(lr.canonical(data)==raw and set(data)=={'inputs','training'} and
          len(data['inputs'])==len(data['training'])==8,'extension')
    return data


def strip_clock(log):
    return (log['h'],log['arm'],log['ratings'],
            [(b['block'],b['history'],b['updates']) for b in log['logs']])


def prepare(log,old,h,arm,cache,weights,costs):
    check(log['h']==old['h']==h and log['arm']==old['arm']==arm and
          len(log['logs'])==100 and len(old['logs'])==10 and
          set(log['ratings'])=={'10000'},'history')
    if weights:
        local=json.loads((cache/'learn'/f'{h}-{arm}-extended.json').read_bytes())
        check(strip_clock(local)==strip_clock(log),'local history')
    lr.fee(log['all'])
    for i,b in enumerate(log['logs']):
        lr.fee(b['cost'])
        if i<10:
            check(b==dict(old['logs'][i],cost=b['cost']),'earlier measurements')
    check(all(sum(b['cost'][k] for b in log['logs'])<=log['all'][k] for k in ['wall','cpu'])
          and max(b['cost']['kib'] for b in log['logs'])<=log['all']['kib'],'envelope')
    costs['rebuild_updates']+=sum(b['cost']['cpu'] for b in log['logs'][:10])
    costs['additional_updates']+=sum(b['cost']['cpu'] for b in log['logs'][10:])
    costs['enclosing']+=log['all']['cpu']
    params=lr.initialize(h)
    moments=[(torch.zeros_like(v),torch.zeros_like(v)) for v in params]
    generator=torch.Generator().manual_seed(537100+h)
    return params,moments,generator


def checkpoint(state,held,rating,cache,h,arm,size,weights):
    params=state[0]
    check(lr.validate(params,held)==rating,('validation',h,arm,size))
    if weights:
        lr.verify_weights(params,cache/'learn'/f'{h}-{arm}-{size}.npz')


def learn(state,d,step,arm,log,checks):
    params,moments,gen=state
    x,y=lr.tensors(d,arm=='shift')
    check(len(log['updates'])==24,'block steps')
    for i,reported in enumerate(log['updates']):
        take=torch.randint(len(x),(256,),generator=gen)
        a,b=x[take],y[take]
        loss,norm,g=lr.backward(params,a,b)
        check(reported==[loss,norm],('training',step,i,arm))
        checks['max_norm']=max(checks['max_norm'],norm)
        checks['clipped']+=int(norm+1e-6>2)
        checks['updates']+=1
        if step in (10,50,99) and i==23:
            diff=lr.double_check(params,a,b,g)
            check(diff<1e-6,'independent gradient')
            checks['double_batches']+=1
            checks['max_abs_double']=max(checks['max_abs_double'],diff)
        lr.step(params,moments,24*step+i+1,g,norm)


def summary(old,extended):
    def ratings(data,arm,size):
        return [group[arm]['ratings'][str(size)] for group in data]
    def rows(data,arm,size):
        return np.asarray([r['rows'] for r in ratings(data,arm,size)])
    def comparison(a,b):
        def counts(u,v):
            return [int(np.sum(u<v)),int(np.sum(u==v)),int(np.sum(u>v))]
        return dict(devices=counts(a,b),groups=counts(a.sum(axis=1),b.sum(axis=1)))
    out={}
    live=rows(extended,'live',10000)[:,:,2]
    for arm in ARMS:
        z=rows(extended,arm,10000)
        prior=rows(old,arm,1000)
        check(np.array_equal(z[:,:,[1,3,4,5]],prior[:,:,[1,3,4,5]]),'same validation')
        y=z[:,:,2]
        out[arm]=dict(mean=float(y.mean()),mean_before=float(prior[:,:,2].mean()),
                      group_totals=y.sum(axis=1).astype(int).tolist(),
                      mse=float(np.mean([r['mse'] for r in ratings(extended,arm,10000)])),
                      best_in_slate=int((y==z[:,:,5]).sum()),
                      changed_choices=int((prior[:,:,0]!=z[:,:,0]).sum()),
                      versus_1000=comparison(y,prior[:,:,2]))
        if arm!='live':
            out[arm]['live_versus_this']=comparison(live,y)
    out['prefix']=dict(mean=float(z[:,:,3].mean()),live_versus_this=comparison(live,z[:,:,3]))
    return out


def run(root,cache,data,weights=True):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p,v,old=[lr.read(root,k) for k in ('practice','values','learn')]
    checks=dict(updates=0,max_norm=0.,clipped=0,double_batches=0,max_abs_double=0.,
                train_rows=0,validation_rows=0,seen_in_training=0)
    costs=dict(rebuild_updates=0.,additional_updates=0.,enclosing=0.,
               additional_collection=0.,additional_values=0.)
    seen=set()
    for h in range(8):
        pairs=data['inputs'][h]
        group=data['training'][h]
        check(len(pairs)==90 and set(group)==set(ARMS) and len(p[h])==len(v[h])==11,'coverage')
        entries=list(zip(p[h],v[h],strict=True))+pairs
        for b,(past,val) in enumerate(entries):
            check(past['sha'] not in seen and past['h']==h and past['b']==b,'unique tapes')
            seen.add(past['sha'])
            if b>10:
                costs['additional_collection']+=past['cost']['cpu']
                costs['additional_values']+=val['cost']['cpu']
        held=lr.batch(cache,h,10,v[h][10],p[h][10])
        checks['validation_rows']+=len(held['features'])
        pending={s.tobytes() for s in held['features']}
        states={}
        for arm in ARMS:
            states[arm]=prepare(group[arm],old[h][arm],h,arm,cache,weights,costs)
            checkpoint(states[arm],held,old[h][arm]['ratings']['0'],cache,h,arm,0,weights)
        for step,b in enumerate(BLOCKS):
            paid,value=entries[b]
            d=lr.batch(cache,h,b,value,paid)
            if not step:
                initial=d
            checks['train_rows']+=len(d['features'])
            pending.difference_update(s.tobytes() for s in d['features'])
            for arm in ARMS:
                r=group[arm]['logs'][step]
                claimed=0 if arm=='repeat' else b
                check(r['block']==claimed and r['history']==entries[claimed][1]['history'],'order')
                learn(states[arm],initial if arm=='repeat' else d,step,arm,r,checks)
                if step in (0,9,99):
                    n=100*(step+1)
                    doc=group if step==99 else old[h]
                    checkpoint(states[arm],held,doc[arm]['ratings'][str(n)],cache,h,arm,n,weights)
        checks['seen_in_training']+=sum(s.tobytes() not in pending for s in held['features'])
    check(len(seen)==808 and checks['updates']==57600,'readback')
    return dict(blocks=len(seen),prior_snapshots=72,scaled_snapshots=24,
                replay=checks,validation=summary(old,data['training']),recorded_cpu=costs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--cache',type=Path)
    p.add_argument('--hashes-only',action='store_true')
    args=p.parse_args()
    cache=args.cache or args.root.parent/'work/.cache/marking'
    print(json.dumps(run(args.root,cache,extension(args.root),not args.hashes_only),
                     indent=2,sort_keys=True))
