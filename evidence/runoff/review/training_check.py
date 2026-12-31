"""Check practice inputs, feature visibility, intervention semantics and reported chains.

This is an input reconstruction and a no-gradient check on the initial state.
There is no optimizer call, no checkpoint tensor loading and no new observation.
"""
from collections import Counter
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch
from lab import runoff_writer as writer
from runoff import local

if __package__:
    from . import practice_check as pc
else:
    import practice_check as pc

r=pc.r
check=r.check
MODES=('real','shuffled','cross')


def projected(words):
    # Independent counts on projected two-site and one-site systems.
    data=np.zeros((3240,32),dtype=np.float32)
    def project(i,j):
        lines=[]
        for word in words:
            line=[]
            for token in word:
                site=token//18
                reading=token%18
                line.append(reading if i==site else (18+reading if j==site else token%2))
            lines.append(line)
        return lines
    for i in range(8):
        single=project(i,None)
        for a in range(2,7):
            data[3200+5*i+a-2]=[r.trace(['Direct',[a],[]],q,1)[-1] for q in single]
        for j in range(8):
            if i==j:
                continue
            pair=project(i,j)
            for law,k in enumerate(('Direct','Transit')):
                for a in range(2,7):
                    for b in range(2,7):
                        index=25*(64*law+8*i+j)+5*(a-2)+b-2
                        data[index]=[r.trace([k,[a,b],[(0,1)]],q,2)[-1] for q in pair]
    ref=np.concatenate((local.library(words)[0],writer.single(words))).astype('f')
    self_edges=np.array([j for j in range(3200) if (j//200)%8==(j//25)%8])
    check(len(self_edges)==400,'self edge slots')
    ref[self_edges]=0
    check(np.array_equal(ref,data),'public response table')
    return data,self_edges


def permutations(part,y):
    # Permute each episode's joint observations separately, or derange
    # episode donors independently in every column.
    keys=torch.rand(100,22,generator=torch.Generator().manual_seed(29973+part))
    index=keys.argsort(dim=1).numpy()
    cycle=keys.argsort(dim=0).numpy()
    result={'real':y,'shuffled':y.copy(),'cross':y.copy()}
    result['shuffled'][:,10:]=np.take_along_axis(y[:,10:],index,axis=1)
    donor=np.empty_like(cycle)
    for j,z in enumerate(cycle.T):
        donor[z,j]=np.r_[z[-1],z[:-1]]
    check(np.all(donor!=np.arange(100)[:,None]),'fixed point')
    via_rank=torch.from_numpy(cycle).roll(1,0).gather(0,torch.from_numpy(cycle).argsort(0))
    check(np.array_equal(donor,via_rank.numpy()),'inverse rank assignment')
    result['cross'][:,10:]=np.take_along_axis(y[:,10:],donor,axis=0)
    check(np.array_equal(np.sort(result['cross'][:,10:],axis=0),np.sort(y[:,10:],axis=0)),
          'column distribution')
    check(np.array_equal(np.sort(result['shuffled'][:,10:],axis=1),np.sort(y[:,10:],axis=1)),
          'row distribution')
    check(all(np.array_equal(v[:,:10],y[:,:10]) for v in result.values()),'early contamination')
    return result,index,donor


def schedule(part):
    stream=torch.Generator().manual_seed(30004+part)
    order=[]
    masks=[]
    prefixes=0
    for _ in range(5):
        positions=torch.randperm(100,generator=stream).tolist()
        check(sorted(positions)==list(range(100)),'pass')
        for j in range(0,100,25):
            order.extend(positions[j:j+25])
            reveal=torch.randint(0,21,(25,1),generator=stream).numpy()
            ranks=torch.rand(25,22,generator=stream).argsort(1).numpy()
            prefix=torch.rand(25,1,generator=stream).numpy()>=.5
            prefixes+=int(prefix.sum())
            keep=np.where(prefix,np.arange(22),ranks)<reveal
            check(np.array_equal(keep.sum(1),reveal[:,0]),'revealed counts')
            masks.append(np.column_stack((np.ones((25,10),bool),keep)))
    mask=np.concatenate(masks)
    check(mask[:,:10].all() and np.all((~mask).sum(1)>=2),'at least two held out')
    return np.asarray(order),mask,prefixes


def unpack(y,ix,mask):
    # Independent scatter over public order. Never inspect a hidden value.
    batch=len(y)
    starts=np.empty((batch,8),np.float32)
    for i,(u,v) in enumerate(ix[:8]):
        check(u==v,'solo inlet')
        starts[:,u]=y[:,i+2]
    sign=np.where(starts.sum(axis=1)<0,-1.,1.).astype('f')
    best=np.sort(starts*sign[:,None],axis=1)[:,::-1][:,:4]
    g=np.clip(best.mean(1)/39.,.85,1.15)*sign
    h=starts/g[:,None]
    n=np.zeros((batch,8,8),np.float32)
    pairs=np.zeros_like(n)
    for t,(u,v) in enumerate(ix[8:],10):
        seen=mask[:,t]
        n[seen,u,v]+=1.
        pairs[seen,u,v]+=y[seen,t]
    left,right=h[:,:,None],h[:,None,:]
    contrast=np.zeros_like(n)
    volume=np.zeros_like(n)
    a,b,c=np.where(n>0)
    units=pairs[a,b,c]/n[a,b,c]/g[a]
    contrast[a,b,c]=(units-h[a,b]-h[a,c]+46)/5
    volume[a,b,c]=(units-27)/8
    t=[(left-35)/6,(right-35)/6,(left-right)/10,np.abs(g)[:,None,None]-1,
       np.eye(8,dtype='f'),n,n.transpose(0,2,1),volume,volume.transpose(0,2,1),
       contrast,contrast.transpose(0,2,1)]
    return np.stack(np.broadcast_arrays(*t),axis=-1),g


def compare_features(z,ix,mask):
    ref,scale=unpack(z,ix,mask)
    features,anchor=writer.unpack(torch.from_numpy(z),torch.from_numpy(ix),torch.from_numpy(mask))
    largest=max(np.max(abs(features.numpy()-ref)),np.max(abs(anchor.numpy()-scale)))
    check(largest<1e-5,'feature values')
    return float(largest)


def softmax(x):
    u=np.exp(x-x.max(axis=-1,keepdims=True))
    return u/u.sum(axis=-1,keepdims=True)


def estimate(result,table):
    # Form component contributions before weighting by sign and gain.
    affinity,storage,solo,lag,gain=[z.numpy().astype(float) for z in result]
    direct=1/(1+np.exp(lag))
    timing=np.column_stack((direct,1-direct))
    mass=np.exp(affinity)
    total=np.zeros((len(gain),32))
    weight=softmax(storage)
    free=softmax(solo)
    for i in range(8):
        sub=table[3200+i*5:3200+(i+1)*5]
        total+=(free[:,i]@sub)*mass[:,i,i,None]
        for j in range(8):
            if i==j:
                continue
            for mode in range(2):
                start=25*(64*mode+8*i+j)
                values=weight[:,i,j,mode]@table[start:start+25]
                total+=values*(mass[:,i,j]*timing[:,mode])[:,None]
    coverage=mass.sum(1)+mass.sum(2)-np.diagonal(mass,axis1=1,axis2=2)
    return total*gain[:,None],float(abs(coverage-1).max())


def initial(net,z,ix,mask,table,self_edges):
    y=torch.from_numpy(z)
    active=torch.from_numpy(mask)
    endpoints=torch.from_numpy(ix)
    result=net(y,endpoints,active)
    pred=writer.forecast(result,torch.from_numpy(table))
    # Neither unused opening nor held-out responses should affect any output.
    tamper=y.clone()
    tamper[~active]=float('nan')
    tamper[:,:2]=1e6
    replay=net(tamper,endpoints,active)
    check(all(torch.equal(a,b) for a,b in zip(result,replay,strict=True)),'feedback leak')
    altered=table.copy()
    altered[self_edges]=1e6
    check(torch.equal(pred,writer.forecast(result,torch.from_numpy(altered))),'self-link exposure')
    independent,slack=estimate(result,table)
    error=float(abs(independent-pred.numpy()).max())
    check(error<5e-5,'component mixture')
    real=(pred-y).square()
    held=float((real*(~active)).sum()/(~active).sum())
    seen=float((real[:,2:]*active[:,2:]).sum()/active[:,2:].sum())
    loss=(independent-z)**2
    distinct=[loss[~mask].mean(),loss[:,2:][mask[:,2:]].mean()]
    check(max(abs(held-distinct[0]),abs(seen-distinct[1]))<2e-4,'loss reconstruction')
    return dict(held=held,seen=seen,max_forecast_error=round(error,8),max_mass_error=round(slack,10))


def chain(record,mode,shards,first,weights,params):
    check(record['mode']==mode and record['parameters']==params and record['batch']==25 and
          record['threads']==1 and record['repeats']==5,'training constants')
    initial=record['initial']
    check(initial['weights']==weights and initial['count']==0,'initialization')
    prev=initial['sha']
    history=record['training']
    seen={prev}
    updates=0
    clipped=0
    for j,(block,source) in enumerate(zip(history,shards,strict=True),1):
        check(block['from']==prev and block['mode']==mode and block['input']==source['reply'],'chain')
        check(block['cpu']>=0 and block['wall']>=0 and block['peak']>0,'accounting')
        save=block['save']
        prev=save['sha']
        check(save['count']==100*j and save['bytes']>0 and prev not in seen and
              all(len(bytes.fromhex(save[k]))==32 for k in ('weights','sha')),'save')
        seen.add(prev)
        check(len(block['curves'])==20,'steps')
        for a,b,norm in block['curves']:
            check(all(math.isfinite(z) and z>=0 for z in (a,b,norm)) and norm>0,'curve')
            clipped+=norm>2
            updates+=1
    check(history[0]['curves'][0][:2]==[first['held'],first['seen']],'initial forward loss')
    return dict(updates=updates,reported_above_clip=clipped,terminal=prev,
                reported_cpu=round(sum(v['cpu'] for v in history),6),
                reported_wall=round(sum(v['wall'] for v in history),6),peak=max(v['peak'] for v in history),
                stages={str(i*100):history[i-1]['save']['weights'] for i in (1,10,100)})


def validate_parity(records,real):
    check(len(records)==2,'parity range')
    for a,b in zip(records,real['training'][:2],strict=True):
        for key in ('mode','input','curves','from','save'):
            check(a[key]==b[key],'early parity')
    return len(records)*20


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec=json.loads((root/'practice.json').read_bytes())
    words=pc.plan()
    check(words==spec['x'] and len(spec['shards'])==100,'coverage')
    ix=np.array([[t//18 for t in w[:2]] for w in words[2:]],np.int64)
    check(np.array_equal(ix,writer.endpoints(words).numpy()),'public endpoints')
    table,self_edges=projected(words)
    torch.manual_seed(5090207)
    net=writer.Writer().eval()
    params=sum(t.numel() for t in net.parameters())
    weights=r.sha([[k,r.sha(t.numpy().tobytes())] for k,t in net.state_dict().items()])
    facts=Counter()
    orders=[]
    controls=[]
    first={}
    feature_error=0.
    for j,part in enumerate(spec['shards']):
        raw,_=pc.shard(part,j)
        y=np.asarray(raw,dtype=np.float32)
        data,perm,source=permutations(j,y)
        order,mask,prefix=schedule(j)
        orientations=y[:,2:10].sum(1)<0
        controls.append(r.sha([perm.tolist(),source.tolist()]))
        orders.append(r.sha([order.tolist(),np.packbits(mask,axis=1).tolist()]))
        facts.update(row_passes=len(order),prefix_masks=prefix,unordered_masks=len(order)-prefix,
                     held_targets=int((~mask).sum()),reconstruction_targets=int(mask[:,2:].sum()),
                     within_fixed=int((perm==np.arange(22)).sum()),cross_fixed=int((source==np.arange(100)[:,None]).sum()),
                     cross_other_sign=int((orientations[source]!=orientations[:,None]).sum()))
        for k,v in data.items():
            batch=v[order]
            feature_error=max(feature_error,compare_features(batch,ix,mask))
            if j==0:
                first[k]=initial(net,batch[:25],ix,mask[:25],table,self_edges)
    records={k:json.loads((root/(k+'.json')).read_bytes()) for k in MODES}
    check(len({r.sha(d['initial']) for d in records.values()})==1,'common initialization')
    chains={k:chain(v,k,spec['shards'],first[k],weights,params) for k,v in records.items()}
    parity=validate_parity(json.loads((root/'parity.json').read_bytes()),records['real'])
    return dict(parameters=params,initial=weights,tables=r.sha(table.astype('<i2').tobytes()),
                schedule=r.sha(orders),controls=r.sha(controls),inputs=facts,feature_max_error=feature_error,
                first=first,reported=chains,parity_updates=parity)


if __name__=='__main__':
    print(r.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('runoff'))).decode())
