"""Reconstruct training and held practice validation, using no campaign imports."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations,product
import base64
from functools import lru_cache
import lzma
import json
from pathlib import Path
from random import Random
import sys

import numpy as np
import torch
from torch import nn


ROOT=Path('rheology/.cache')
COUNTS=(0,100,1000,10000)
MODES=('live','flat','shuffle')
GROUPS=range(20,28)
N=468
BASIS=tuple(product(range(6,19),range(1,7),range(1,7)))+tuple(product([0],range(1,11),range(1,11)))
SCALE=np.array([1 if c else 24-a for c,a,b in BASIS],dtype=np.int32)
SIMPLE={kind:[j for j,(c,a,b) in enumerate(BASIS) if (j<N)==kind and (a==b or a==1 or b==1)]
        for kind in [False,True]}
torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:
    torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def ensure(condition,text):
    if not condition:
        raise ValueError(text)


def checksum(state):
    h=sha256()
    for name,value in state.items():
        h.update(name.encode('utf-8'))
        h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def commands(r,length):
    return tuple((r.randrange(25),r.randrange(3)+1) for _ in range(length))


def library():
    vendor=Random(762501)
    zero=((0,1),)
    words=[zero*6,zero*5+((24,1),)]
    for j in range(4094):
        first=6-(1,2,3,6)[j%4]
        words.append(zero*first+commands(vendor,6)[first:])
    words.extend(commands(vendor,n) for _ in range(1024) for n in (10,14))
    return words


def responses(words):
    c,a,b=np.array(BASIS,dtype=np.int16).T
    val=np.empty((len(words),len(c)),dtype=np.int16)
    for length in sorted({len(w) for w in words}):
        index=[j for j,w in enumerate(words) if len(w)==length]
        for i in range(0,len(index),96):
            which=index[i:i+96]
            current=np.zeros((len(which),len(c)),dtype=np.int16)
            for displacement,normal in np.array([words[h] for h in which],dtype=np.int16).transpose(1,2,0):
                x,p=displacement[:,None],normal[:,None]
                onset=x-p*a
                release=x+p*b
                current[:,:N]=(onset[:,:N]>=c[:N])|((release[:,:N]>c[:N])&(current[:,:N]>0))
                current[:,N:]=np.clip(current[:,N:],onset[:,N:],release[:,N:])
            val[which]=current
    return val


class Reader(nn.Module):
    """The module names fix the canonical parameter order in the saved hashes."""
    def __init__(self,flat,width,rounds):
        super().__init__()
        self.steps=rounds
        self.feed_forward=flat
        self.event=nn.Sequential(nn.Linear(9,width),nn.Tanh())
        if self.feed_forward:
            flat_layers=[]
            for j in range(3):
                if j:
                    flat_layers.append(nn.SiLU())
                flat_layers.append(nn.Linear(width,width))
            self.encoder=nn.Sequential(*flat_layers)
        else:
            self.encoder=nn.GRU(input_size=width,hidden_size=width,batch_first=True)
        self.local=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,1))
        self.summary=nn.Linear(width,4)
        self.mix=nn.Sequential(nn.Linear(6+width,32),nn.SiLU(),nn.Linear(32,1))

    def solve(self,sensor,reply,guidance):
        count,n,cols=sensor.size()
        mass=sensor.new_full((count,cols),1/cols)
        previous=mass.new_zeros(mass.size())
        control,offset,code,logit=guidance.unbind(1)
        regularizer=.0005+.03*logit.sigmoid()
        typical=sensor.mean(dim=1)

        def predict():
            return torch.matmul(sensor,mass.unsqueeze(-1)).squeeze(-1)

        for _ in range(self.steps):
            expectation=predict()
            centered=sensor-expectation.unsqueeze(-1)
            gram=torch.matmul(centered*mass.unsqueeze(1),centered.transpose(-1,-2))
            gram=gram+regularizer[:,None,None]*torch.eye(n,dtype=sensor.dtype)
            residue=(reply-expectation).unsqueeze(-1)
            conditioned=torch.linalg.solve(gram,residue)
            change=torch.matmul(centered.transpose(1,2),conditioned).squeeze(-1)
            data=torch.stack((change,abs(change),previous,(mass*cols+1.e-6).log(),
                              typical,(centered*reply.unsqueeze(2)).mean(1),
                              control.unsqueeze(1)+0*mass,code.unsqueeze(1)+0*mass),dim=2)
            u=1+change+self.local(data).squeeze(-1)+offset.unsqueeze(1)
            scaled=mass*(torch.nn.functional.softplus(2*u)+.003)
            mass=.99*(scaled/scaled.sum(dim=1,keepdim=True))+.01/cols
            previous=change
        err=reply-predict()
        metrics=torch.stack((abs(err).mean(1)*10,err.square().mean(1)*100,
                             (residue*conditioned).mean((1,2))),dim=1)
        return mass,metrics

    def forward(self,sensor,reply):
        models=sensor.split([N,len(BASIS)-N],dim=2)
        features=[reply]
        for x in models:
            avg=x.mean(2)
            features.extend((avg,x.var(2,unbiased=False),abs(avg-reply),(reply-avg)**2))
        seq=self.event(torch.stack(features,dim=2))
        if self.feed_forward:
            encoded=self.encoder(seq.mean(1))
        else:
            _,final=self.encoder(seq)
            encoded=final[-1]
        guides=self.summary(encoded)
        l,left=self.solve(models[0],reply,guides)
        r,right=self.solve(models[1],reply,guides)
        mixing=self.mix(torch.cat([encoded,left,right],1)).sigmoid()
        return torch.cat((mixing*l,(1-mixing)*r),dim=1)


def sample(matrix,indices,readings,length,swap=False):
    support=indices[:,:length]
    hidden=indices[:,32:]
    polarity=np.where(readings[:,0]==0,1,-1)
    labels=(readings-readings[:,0:1])*polarity[:,None]/1000
    target=labels[:,32:]
    if swap:
        target=np.concatenate((target[-1:],target[:-1]))
    return tuple(torch.tensor(v,dtype=torch.float32)
                 for v in (matrix[support],labels[:,:length],matrix[hidden],target))


def residual(net,example):
    past,reply,later,truth=example
    posterior=net(past,reply)
    return torch.matmul(later,posterior[:,:,None]).squeeze(2)-truth


def objective(net,example):
    return (residual(net,example)**2+.0001).sqrt().mean()


def step(net,adam,data,order,matrix,mode):
    rows=slice(25*order,25*(order+1))
    example=sample(matrix,data['keys'][rows],data['ys'][rows],
                   (8,12,16,16,24,32)[order%6],mode=='shuffle')
    adam.zero_grad(set_to_none=True)
    cost=objective(net,example)
    cost.backward()
    norm=nn.utils.clip_grad_norm_(list(net.parameters()),max_norm=1.)
    ensure(torch.isfinite(norm),'nonfinite gradient')
    adam.step()
    return [float(cost.detach()),float(norm)]


@torch.no_grad()
def validation(net,batch):
    delta=abs(residual(net,batch))
    return [float(delta.mean()),float((delta<=.02).float().mean())]


def net_config(mode):
    return dict(flat=mode=='flat',rounds={'once':1,'four':4}.get(mode,2),
                width=64 if mode=='narrow' else 128)


def initial(h,mode):
    torch.manual_seed(h+32516)
    net=Reader(**net_config(mode))
    return net,torch.optim.AdamW(net.parameters(),lr=.002)


@lru_cache(None)
def archive():
    rows=[json.loads(line) for line in lzma.decompress(base64.b64decode(
        Path('rheology/training.xz.b64').read_bytes())).splitlines()]
    exact={(r['mode'],r['group'],r['n']):r for r in rows}
    ensure(len(rows)==len(exact)==96 and set(exact)==set(product(MODES,GROUPS,COUNTS)),
           'training archive membership')
    return exact


def load(mode,h,n):
    file=f'{mode}-{h}-{n}'
    bundle=torch.load(ROOT/f'model-{file}.pt',weights_only=True,map_location='cpu')
    meta=json.loads((ROOT/f'meta-{file}.json').read_text())
    ensure(meta==bundle['stats'],f'local metadata {file}')
    # New runs have different acquisition and training time and process peaks.
    # Keep every deterministic field bound to the original training ledger.
    def evidence(row):
        return {k:v for k,v in row.items() if k not in ('cpu','wall','peak','collected')}
    ensure(evidence(meta)==evidence(archive()[mode,h,n]),f'archived metadata {file}')
    return bundle,meta


def same(a,b):
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def reproduce(h,mode,matrix,data,stop=10000):
    net,adam=initial(h,mode)
    previous=0
    hashes=[]
    for end in COUNTS:
        if end>stop:
            break
        bundle,meta=load(mode,h,end)
        losses=[step(net,adam,data,q,matrix,mode) for q in range(previous//25,end//25)]
        block_mean=np.mean(losses,axis=0).tolist() if losses else None
        path_hash=checksum(net.state_dict())
        print(mode,h,end,path_hash,file=sys.stderr,flush=True)
        ensure(block_mean==meta['mean'],f'optimization trajectory {block_mean} versus {meta["mean"]}')
        ensure(path_hash==meta['hash'],'training hash')
        ensure(same(adam.state_dict(),bundle['optimizer']),'optimizer state')
        hashes.append(path_hash)
        previous=end
    return hashes


def resume(h,mode,matrix,data,start=1000):
    # Reset the process-visible model and Adam first. Only the checkpoint and
    # the public data determine the future path. Compare all moments at 10k.
    prior,_=load(mode,h,start)
    net=Reader(**net_config(mode))
    adam=torch.optim.AdamW(net.parameters(),lr=.002)
    net.load_state_dict(prior['weights'])
    adam.load_state_dict(prior['optimizer'])
    for q in range(start//25,400):
        step(net,adam,data,q,matrix,mode)
    stored,meta=load(mode,h,10000)
    result=checksum(net.state_dict())
    ensure(result==meta['hash'] and same(adam.state_dict(),stored['optimizer']),'resume parity')
    return dict(group=h,mode=mode,from_rows=start,through_rows=10000,hash=result)


def training_replay(matrix,h=20):
    with np.load(ROOT/f'paid-{h}.npz',allow_pickle=False) as f:
        data=dict(f)
    runs={mode:reproduce(h,mode,matrix,data) for mode in MODES}
    resumed=resume(h,'live',matrix,data)
    return dict(group=h,from_scratch=runs,resumed=resumed)


def regenerate(h,start,n,raw):
    indices=np.empty((n,64),dtype=np.int16)
    parts=np.zeros((n,5),dtype=np.int16)
    weights=np.zeros_like(parts,dtype=np.int32)
    flips=np.empty(n,bool)
    devices=[]
    for r in range(n):
        gen=Random(194002110+20000*h+start+r)
        snap=bool(gen.getrandbits(1))
        order=gen.randrange(2,6)
        ids=gen.sample(SIMPLE[snap],order)
        gain=[gen.randrange(1,9) for _ in ids]
        parts[r,:order]=ids
        weights[r,:order]=gain
        flips[r]=gen.getrandbits(1)
        indices[r,:2]=0,1
        indices[r,2:32]=gen.sample(range(2,4096),30)
        indices[r,32:]=gen.sample(range(4096,6144),32)
        devices.append(frozenset(zip(ids,gain)))
    top=(SCALE[parts]*weights).sum(1,keepdims=True)
    meter=np.empty_like(indices)
    for i in range(0,n,512):
        block=slice(i,i+512)
        active=raw[indices[block,:,None],parts[block,None,:]]
        amount=(active*weights[block,None,:]).sum(2)*1000
        den=top[block]
        digit,remainder=np.divmod(amount,den)
        increment=(2*remainder>den)|((2*remainder==den)&(digit%2==1))
        value=digit+increment
        meter[block]=np.where(flips[block,None],1000-value,value)
    return indices,meter,devices


def atom_ids(device):
    return frozenset(j for j,_ in device)


def evaluation_atoms(h,snap):
    g=Random(329145+h)
    pool=range(N) if snap else range(N,len(BASIS))
    return frozenset((k,g.randrange(1,9)) for k in g.sample(pool,8))


def common_subsets(target,systems):
    hits=Counter()
    for s in systems:
        common=target&s
        hits.update(c for k in range(1,len(common)+1) for c in combinations(sorted(common),k))
    return [sum(len(c)==size for c in hits) for size in range(1,6)]


def overlaps(h,train,val,bank,indices,valid):
    practice_goals={bank[j] for j in np.unique(indices[:,32:])}
    validation_goals=[bank[j] for j in valid[:,32:].flatten()]
    test_generator=Random(841302+h)
    evaluation_goals=[commands(test_generator,l) for l in (10,14) for _ in range(64)]
    keysets=[atom_ids(z) for z in train]
    charts=set(keysets)
    signed=set(train)
    shifted=indices[:,32:].reshape(400,25,32)
    same_word=int((shifted==np.roll(shifted,1,axis=1)).sum())
    info=dict(sets=len(charts),weighted_sets=len(signed),
              valid_seen_subset=sum(atom_ids(s) in charts for s in val),
              valid_seen_weighted=sum(s in signed for s in val),
              future_bank_used=len(practice_goals),
              validation_words_reused=sum(w in practice_goals for w in validation_goals),
              evaluation_words_reused=sum(w in practice_goals for w in evaluation_goals),
              shifted_word_matches=same_word)
    for name,snap in (('snap',True),('slide',False)):
        test=evaluation_atoms(h,snap)
        block={}
        for n in COUNTS[1:]:
            group=train[:n]
            block[str(n)]=dict(atoms=common_subsets(atom_ids(test),keysets[:n]),
                                weighted=common_subsets(test,group))
        block['simple']=len(atom_ids(test)&set(SIMPLE[snap]))
        block['seen']=len(set().union(*keysets)&set(SIMPLE[snap]))
        block['episodes']=sum((min(atom_ids(s))<N)==snap for s in train)
        info[name]=block
    return info


def read_paid(h,raw,bank,public=False):
    if not public:
        with np.load(ROOT/f'paid-{h}.npz',allow_pickle=False) as file:
            stored=dict(file)
    fees=np.array([2+2*len(w) for w in bank])
    observations,labels,train=regenerate(h,0,10000,raw)
    valid,replies,held=regenerate(h,16000,96,raw)
    price=int(fees[observations].sum())
    val_price=int(fees[valid].sum())
    for tag,value in [('keys',observations),('ys',labels),('cost',price),
                      ('val',valid),('vys',replies),('vfee',val_price)]:
        if not public:
            ensure(np.array_equal(stored[tag],value),f'paid regeneration {h}, {tag}')
    recon=dict(keys=observations,ys=labels,cost=price,val=valid,vys=replies,
               vfee=val_price,elapsed=archive()['live',h,0]['collected'] if public else float(stored['elapsed']))
    info=overlaps(h,train,held,bank,observations,valid)
    info['vfee']=val_price
    info['full_price']=price
    return recon,info


def gradient(net,example):
    net.double()
    tiny=tuple(z[:6].double() for z in example)
    objective(net,tiny).backward()
    param=net.local[0].weight
    coord=int(param.grad.abs().argmax())
    analytical=float(param.grad.flatten()[coord])
    with torch.no_grad():
        vec=param.view(-1)
        old=float(vec[coord])
        obj=[]
        for step_size in [1.e-5,-1.e-5]:
            vec[coord]=old+step_size
            obj.append(float(objective(net,tiny)))
        vec[coord]=old
    numeric=(obj[0]-obj[1])/2.e-5
    ensure(abs(analytical)>1.e-9 and abs(numeric-analytical)<1.e-6,'independent gradient')
    return [analytical,numeric]


def source():
    h=sha256()
    for name in ('lab/path_learn.py','lab/path_memory.py','rheology/teach.py',
                 'rheology/experience.py','rheology/host.py'):
        h.update(Path(name).read_bytes())
    return h.hexdigest()


def audit_family(h,mode,evidence,features,public=False,keep=None):
    ref=source()
    batch=sample(features,evidence['val'],evidence['vys'],16)
    net,adam=initial(h,mode)
    result=[]
    start=0
    for n in COUNTS:
        if public:
            # Public archive replay with no access to the original checkpoint.
            meta=archive()[mode,h,n]
            costs=[step(net,adam,evidence,q,features,mode) for q in range(start//25,n//25)]
            ensure((np.mean(costs,0).tolist() if costs else None)==meta['mean'],'training costs')
            bundle=dict(weights=net.state_dict(),optimizer=adam.state_dict(),
                        hash=checksum(net.state_dict()),config=net_config(mode),source=ref)
        else:
            bundle,meta=load(mode,h,n)
        ensure((meta['group'],meta['mode'],meta['start'],meta['n'])==(h,mode,start,n),'prefix')
        ensure(bundle['config']==meta['config']==net_config(mode),'configuration')
        ensure(bundle['source']==meta['source']==ref,'code snapshot')
        ensure(bundle['hash']==meta['hash']==checksum(bundle['weights']),'weight hash')
        ensure(meta['full_price']==evidence['cost'] and meta['vfee']==evidence['vfee'],'price')
        ensure(meta['collected']==evidence['elapsed'],'collection clock mismatch')
        ensure(meta['cpu']>0 and meta['wall']>0 and meta['peak']>0,'resource markers')
        digest=sha256(evidence['keys'][:n].tobytes()+evidence['ys'][:n].tobytes()).hexdigest()
        ensure(meta['data']==digest,'practice digest')
        if n==0:
            ensure(checksum(net.state_dict())==meta['hash'],'initialization')
        net.load_state_dict(bundle['weights'],strict=True)
        states=bundle['optimizer']['state']
        ensure(len(states)==(len(list(net.parameters())) if n else 0),'optimizer tensors')
        for state,param in zip(states.values(),net.parameters()):
            ensure(int(state['step'])==n//25,'optimizer age')
            for key in ('exp_avg','exp_avg_sq'):
                ensure(state[key].shape==param.shape and torch.isfinite(state[key]).all(),'Adam state')
        metrics=validation(net,batch)
        ensure(metrics==meta['validation'],f'held validation {metrics} versus {meta["validation"]}')
        if not n:
            probe_net=Reader(**net_config(mode))
            probe_net.load_state_dict(net.state_dict())
            probe=gradient(probe_net,batch)
            ensure(np.allclose(meta['gradient'],probe,rtol=0,atol=1.e-10),'gradients')
        else:
            ensure(meta['gradient'] is None,'unexpected derivative record')
        if keep is not None:
            keep[mode,n]={name:val.detach().clone() for name,val in net.state_dict().items()}
        result.append(dict(n=n,hash=meta['hash'],validation=metrics))
        start=n
    return result


def audit(modes=MODES,public=False):
    bank=library()
    raw=responses(bank)
    features=(raw/SCALE).astype(np.float32)
    data={}
    validation_scores={}
    for h in GROUPS:
        evidence,group=read_paid(h,raw,bank,public)
        group['checkpoints']={mode:audit_family(h,mode,evidence,features,public) for mode in modes}
        data[str(h)]=group
        print('paid and validation',h,file=sys.stderr,flush=True)
    for mode in modes:
        results=[[entry['validation'] for entry in group['checkpoints'][mode]]
                 for group in data.values()]
        validation_scores[mode]=np.mean(results,axis=0).tolist()
    totals={key:sum(d[key] for d in data.values()) for key in
            ('vfee','full_price','evaluation_words_reused','validation_words_reused',
             'valid_seen_subset','valid_seen_weighted','shifted_word_matches')}
    for label in ('snap','slide'):
        total={}
        for n in COUNTS[1:]:
            total[str(n)]={k:np.sum([d[label][str(n)][k] for d in data.values()],0).tolist()
                           for k in ('atoms','weighted')}
        totals[label]=total
    sizes={m:sum(v.numel() for v in Reader(**net_config(m)).parameters()) for m in modes}
    return dict(groups=data,means=validation_scores,totals=totals,parameters=sizes,
                source=source(),distinct_words=[len(set(bank[:4096])),len(set(bank[4096:]))])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('validation','replay','public'))
    option=parser.parse_args().command
    if option=='replay':
        output=training_replay((responses(library())/SCALE).astype(np.float32))
    else:
        output=audit(public=option=='public')
    print(json.dumps(output,sort_keys=True))
