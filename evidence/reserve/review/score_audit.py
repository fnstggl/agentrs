"""Public validation readback from fixed tensors. No updates, solver or deployment."""
from collections import defaultdict,Counter
from hashlib import sha256
import argparse
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as fn

if __package__:
    from . import practice_audit as source
else:
    import practice_audit as source

check=source.check
ROOT=source.ROOT
MODES={'real':2,'local':0,'scrambled':2}
EPOCHS=(0,1,4,8,12)
SHAPES={'emb.weight':(32,60),'emb.bias':(32,),'update.weight':(32,96),
        'update.bias':(32,),'pred.weight':(1,32),'pred.bias':(1,)}


def direct(paid):
    """Decide directly exposed pairs using only the prefix and observed repeats."""
    x,y=paid
    flip=y[0][0]
    got={}
    for w,response in zip(x[:16],y[:16],strict=True):
        seen=Counter()
        fill=False
        for role,value in zip(w,response,strict=True):
            if not role:
                continue
            seen[role]+=1
            if len(seen)>2:
                break
            if seen[role]==2:
                if len(seen)==2 and min(seen.values())==2:
                    if fill:
                        pair=tuple(sorted(seen))
                        refuse=1^value^flip
                        check(got.setdefault(pair,refuse)==refuse,'direct contradiction')
                    break
                fill=bool(value^flip)
    return got


def summarize(paid,n=14):
    """Integer counters per role and ordered context, independent of future orders."""
    x,y=paid
    flip=y[0][0]
    marginal=np.zeros((n,20),np.float32)
    conditioned=np.zeros((n,n,40),np.float32)
    for w,r in zip(x[:16],y[:16],strict=True):
        kept=Counter()
        for job,b in zip(w,r,strict=True):
            if job==0:
                continue
            yes=b^flip
            index=min(4,sum(kept.values())//2)+5*yes+10*(kept[job]>0)
            marginal[job-1,index]+=1
            for earlier,multiplicity in kept.items():
                if earlier!=job:
                    conditioned[job-1,earlier-1,index+20*(multiplicity>1)]+=1
            if yes:
                kept[job]+=1
    a,b=np.log1p(conditioned),np.log1p(marginal)
    return np.dstack([a+a.swapaxes(0,1),b[:,None,:]+b[None,:,:]])


def take(data):
    tests=np.array([source.targets(paid) for paid in data])
    embeddings=np.array([summarize(paid) for paid in data])
    return embeddings,tests[:,:,:2]-1,tests[:,:,2]


def load(train,h,m,e,meta,order,start):
    row=meta['runs'][m][e]
    check((row['h'],row['mode'],row['epoch'])==(h,m,e),'epoch membership')
    source.telemetry(row['cost'])
    obj=torch.load(train/str(h)/m/(str(e)+'.pt'),map_location='cpu',weights_only=True)
    state=obj.pop('state')
    opt=obj.pop('optim')
    check(set(obj)==set(row) and all(row[k]==obj[k] for k in row if k!='cost'),'checkpoint metadata')
    check(list(state)==list(SHAPES) and all(t.shape==SHAPES[k] and t.dtype==torch.float32
        and torch.isfinite(t).all() for k,t in state.items()),'parameter schema')
    signature=sha256()
    for k,v in state.items():
        signature.update(k.encode())
        signature.update(v.numpy().tobytes())
    check(signature.hexdigest()==row['sha'],'parameter lock')
    if e==0:
        check(not row['info'] and not opt['state'] and all(torch.equal(state[k],v)
              for k,v in start.items()),'seeded common start')
    else:
        check(len(row['info']['updates'])==25 and all(
             len(pair)==2 and all(math.isfinite(v) and v>=0 for v in pair)
             for pair in row['info']['updates']),'update logs')
        check(source.digest(order.tobytes())==row['info']['order'],'order lock')
        active={0,1,4,5} if m=='local' else set(range(6))
        check(set(opt['state'])==active and all(float(v['step'])==25*e
              for v in opt['state'].values()),'AdamW step counters')
    if m=='local':
        check(all(torch.equal(start['update.'+suffix],state['update.'+suffix])
                  for suffix in ('weight','bias')),'unused depth')
    return state


def initial(h):
    torch.manual_seed(852400+h)
    ans={}
    for name,n,d in [('emb',60,32),('update',96,32),('pred',32,1)]:
        w=torch.empty(d,n)
        fn_init=torch.nn.init
        fn_init.kaiming_uniform_(w,a=math.sqrt(5))
        scale=1/math.sqrt(n)
        ans[name+'.weight']=w
        ans[name+'.bias']=torch.empty(d).uniform_(-scale,scale)
    return ans


def forward(state,features,pairs,depth):
    """Recreate published float32 operations with explicit flattened matrix batches."""
    n=features.shape[-2]
    v=torch.from_numpy(features)
    def affine(name,u):
        return fn.linear(u,state[name+'.weight'],state[name+'.bias'])
    def mask(u):
        i=range(n)
        u[:,i,i,:]=0
        return u
    z=mask(torch.tanh(affine('emb',v)))
    for _ in range(depth):
        m=z.mean(dim=2)
        t=z.transpose(1,3).transpose(2,3).reshape(-1,n,n)
        w=torch.bmm(t,t).reshape(len(z),32,n,n).movedim(1,3)/math.sqrt(n-2)
        u=torch.cat((z,m.unsqueeze(2)+m.unsqueeze(1),w),-1)
        z=mask(z+affine('update',u).tanh())
    all_scores=affine('pred',z).squeeze(-1)
    return all_scores[torch.arange(len(z))[:,None],pairs[...,0],pairs[...,1]]


def high_precision(state,features,pairs,depth):
    """Independent binary64 arithmetic, including an explicit contraction over the middle role."""
    params={k:v.numpy().astype(np.float64) for k,v in state.items()}
    n=features.shape[1]
    off=(1-np.eye(n))[None,:,:,None]
    def linear(k,x):
        return x@params[k+'.weight'].T+params[k+'.bias']
    z=off*np.tanh(linear('emb',features.astype(np.float64)))
    for _ in range(depth):
        av=z.sum(axis=2)/n
        paths=np.einsum('bijc,bjkc->bikc',z,z)/math.sqrt(n-2)
        z=off*(z+np.tanh(linear('update',np.concatenate(
                   [z,av[:,None]+av[:,:,None],paths],axis=-1))))
    chosen=z[np.arange(len(z))[:,None],pairs[...,0],pairs[...,1]]
    return linear('pred',chosen)[...,0]


def report(logits,truth):
    prob=1/(1+np.exp(-logits))
    return dict(n=int(truth.size),denied=int(truth.sum()),
                log_loss=float(np.mean(np.logaddexp(0,logits)-truth*logits)),
                brier=float(np.mean((prob-truth)**2)),
                accuracy=float(np.mean((logits>=0)==truth)))


def match(scores,truth,info):
    logits=scores.numpy().astype(np.float64)
    check(np.array_equal(logits,info['logits']),'validation logits')
    outcome=report(logits,truth)
    check(all(abs(outcome[k]-info[k])<2e-6 for k in ('log_loss','accuracy','brier')),
          'validation statistic')
    return logits


def audit(train):
    raw=source.gzip.decompress((ROOT/"validation.json.gz").read_bytes())
    held=source.json.loads(raw)
    numeric=[dict(v,estimates={k:{int(i):s for i,s in values.items()} for k,values in v["estimates"].items()}) for v in held]
    check(raw==source.canonical(numeric),"numeric epoch keys")
    check(len(held)==8,'validation count')
    ids=np.arange(1000)
    pooled=defaultdict(list)
    strata=defaultdict(list)
    err=0.
    loss_error=0.
    changed=0
    rate=[]
    for h,validation in enumerate(held):
        meta=source.read(ROOT/f'learn-{h}.json.gz')
        ledger=source.read(ROOT/f'practice-{h}.json.gz')
        check(meta['h']==h==validation['h'] and set(meta['runs'])==set(validation['estimates'])==set(MODES),
              'history coverage')
        source.telemetry(validation['cost'])
        source.telemetry(meta['setup'])
        order=np.random.default_rng(853400+h)
        permutations=[order.permutation(ids) for _ in range(12)]
        subset=set(int(i) for sh in permutations for i in sh[:40])
        train_examples={}
        labels=[]
        for i in ids:
            datum,_=source.regenerate(h,int(i))
            check(source.digest(datum)==ledger[0]['units'][i],'training history')
            labels.append([z for _,_,z in source.targets(datum)])
            if i in subset:
                train_examples[i]=datum
        y=np.array(labels,np.float32)
        prior=float(y.mean())
        rate.append(prior)
        check(meta['train_rate']==prior,'blind prior')
        scrambled=np.random.default_rng(854400+h).permuted(y.copy(),axis=1)
        check(np.array_equal(y.sum(1),scrambled.sum(1)),'scrambled count')
        changed+=int((y!=scrambled).sum())
        probes=[take([train_examples[i] for i in order[:40]]) for order in permutations]
        data=[source.regenerate(h,i)[0] for i in range(1000,1064)]
        check(source.digest(data)==ledger[1]['sha'],'holdout commitment')
        feats,pairs,truth=take(data)
        check(np.array_equal(truth,validation['truth']),'validation truth')
        available=[]
        for paid in data:
            seen=direct(paid)
            available.append([])
            for a,b,no in source.targets(paid):
                available[-1].append((a,b) in seen)
                if (a,b) in seen:
                    check(seen[a,b]==no,'direct inference')
        strata['direct'].append(np.array(available))
        strata['truth'].append(truth)
        baseline=torch.full(truth.shape,prior,dtype=torch.float32).logit()
        pooled['blind'].append(match(baseline,truth,validation['blind']))
        start=initial(h)
        for m,depth in MODES.items():
            estimates=validation['estimates'][m]
            check(set(estimates)=={str(e) for e in EPOCHS} and len(meta['runs'][m])==13,'learning history')
            for e in range(13):
                params=load(train,h,m,e,meta,permutations[e-1],start)
                if e in EPOCHS:
                    pred=forward(params,feats,pairs,depth)
                    z=match(pred,truth,estimates[str(e)])
                    if e in (0,12):
                        pooled[m+str(e)].append(z)
                    delta=np.max(np.abs(z-high_precision(params,feats,pairs,depth)))
                    check(delta<5e-5,'float64 forward')
                    err=max(err,float(delta))
                if e<12:
                    # Evaluate pre-update loss only. No loss_error or parameter updates.
                    tx,tp,ty=probes[e]
                    ids0=permutations[e][:40]
                    check(np.array_equal(ty,y[ids0]),'label selection')
                    if m=='scrambled':
                        ty=scrambled[ids0]
                    logits=forward(params,tx,tp,depth).numpy().astype(np.float64)
                    diff=abs(report(logits,ty)['log_loss']-meta['runs'][m][e+1]['info']['updates'][0][0])
                    check(diff<2e-6,'epoch-start loss')
                    loss_error=max(loss_error,diff)
    direct_mask,target=[np.vstack(strata[k]) for k in ('direct','truth')]
    masks={'all':np.ones_like(direct_mask),'direct':direct_mask,'other':~direct_mask}
    summaries={}
    for m,z in pooled.items():
        joined=np.vstack(z)
        summaries[m]={key:report(joined[b],target[b]) for key,b in masks.items()}
    return dict(training_rates=rate,shuffled_bits_changed=changed,checkpoint_count=8*3*13,
                epoch_start_losses=8*3*12,max_abs_start_loss_error=loss_error,
                frozen_predictions=int(target.size*(1+3*len(EPOCHS))),
                max_abs_float64_difference=err,metrics=summaries)


if __name__=='__main__':
    argparse_=argparse.ArgumentParser()
    argparse_.add_argument('--train',type=Path,default=source.CACHE.parent/'train')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        print(source.canonical(audit(argparse_.parse_args().train)).decode())
