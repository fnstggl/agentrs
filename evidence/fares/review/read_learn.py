"""Independent signal reconstruction on the recorded practice histories."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


ROOT=Path('fares')
PRIOR=Path('work/.cache/fares/prior')
SIZES=(0,100,1000,10000)
B=25

# Each public design is a list of anonymous indices and elapsed durations.
SHAPES=np.asarray([
    [[0,1,2,3,2,3,4,4],[4,1,4,1,4,1,4,1]],
    [[0,1,2,1,3,1,3,1],[2,2,2,2,2,2,2,2]],
    [[0,1,2,0,1,2,3,4],[1,1,1,2,1,1,2,2]],
    [[0,1,2,0,3,1,2,0],[1,2,1,1,1,1,2,1]],
    [[0,1,2,0,1,3,2,0],[1,1,2,1,1,1,1,1]],
])


def require(ok,name='learning receipt'):
    if not ok:
        raise ValueError(name)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(nums):
    return sha(b''.join(np.asarray(z.detach() if torch.is_tensor(z) else z).tobytes()
                        for z in nums))


def public_orders(r,n):
    shape=(B,16)
    x=r.integers(n*4,size=shape+(8,))
    names=np.argsort(r.random(shape+(n,)),axis=-1)
    policy=r.integers(6,size=(B,1))
    selector=r.integers(6,size=shape)
    m=np.where(policy<5,policy,selector)
    i,j=np.where(m<5)
    chosen=SHAPES[m[i,j]]
    x[i,j]=4*np.take_along_axis(names[i,j],chosen[:,0],1)+chosen[:,1]-1
    new=r.random(shape)<.25
    x[new]=r.integers(n*4,size=(new.sum(),8))
    x[:,:3]=[[3]*8,[3,0]*4,[1]*8]
    return x


def trials(ids):
    a,b=np.moveaxis(ids,2,0)
    ans=np.broadcast_to((4*a)[...,None,None],(len(a),8,2,8)).copy()
    ans[:,:,0,::2]+=3
    ans[:,:,1,::2]=4*b[:,:,None]+3
    ans[:,7,1]=4*a[:,7,None]+1
    return ans.reshape(len(a),16,8)


def clean(x,group,life,refresh):
    # Hold an expiry per route class and per full itinerary. Each
    # flattened column here is one independently reset order.
    b,k,d=x.shape
    mask=np.arange(b).repeat(k)
    route=group[mask[:,None],x.reshape(-1,d)//4]
    t=(x.reshape(-1,d)%4+1).cumsum(1)
    ttl=np.repeat(np.ravel(life),k)
    always=np.repeat(np.ravel(refresh),k).astype(bool)
    ends=np.zeros((4,b*k),int)
    total=np.zeros(b*k,int)
    lanes=np.arange(b*k)
    for pos in range(d):
        key=route[:,pos]
        paid=t[:,pos]>ends[key,lanes]
        total+=paid
        update=paid|always
        ends[key[update],lanes[update]]=t[update,pos]+ttl[update]
    return total.reshape(b,k)


def episode(h,j):
    r=np.random.default_rng([710213,h,j])
    n=4*int(r.integers(3,6))
    group=np.argsort(r.random((B,n)),axis=1)//(n//4)
    require(np.all(np.sort(group,axis=1)==np.arange(n)//(n//4)))
    ttl=r.integers(2,4,size=B)
    clock=r.integers(2,size=B)
    sign=np.where(r.integers(2,size=B)==0,1,-1)

    def meter(seq):
        amount=clean(seq,group,ttl,clock)
        fault=r.random(amount.shape)<.1
        offset=r.integers(1,9,size=amount.shape)
        y=np.where(fault,(amount+offset)%9,amount)
        return y*sign[:,None],amount

    x=public_orders(r,n)
    y,truth=meter(x)
    ids=np.argsort(r.random((B,8,n)),axis=-1)[:,:,:2]
    require(np.all(ids[:,:,0]!=ids[:,:,1]))
    words=trials(ids)
    used=False

    def measure():
        nonlocal used
        require(not used,'duplicate measurement')
        used=True
        replies,answers=meter(words)
        # The following identities are for the reader after commitment.
        ga,gb=group[np.arange(B)[:,None,None],ids].transpose(2,0,1)
        same=ga[:,:7]==gb[:,:7]
        require(np.all(answers[:,::2]==4),'anchor price')
        require(np.array_equal(answers[:,1:14:2],np.where(same,4,8)),'two-route change')
        require(np.array_equal(answers[:,-1],4-3*clock),'renewal challenge')
        require(np.array_equal(answers[:,-1],truth[:,2]),'paid clock cue')
        ideal=np.column_stack([2*same-1,.75*(2*clock-1)])
        require(np.array_equal(returns(answers),ideal))
        return replies,ideal
    return (n,x,y,ids,words),measure


def returns(raw):
    b=np.abs(raw.reshape(-1,8,2))
    old=np.broadcast_to(8,b.shape[:2]).copy()
    old[:,-1]=b[:,-1,0]
    new=b[:,:,0].copy()
    new[:,-1]=1
    def utility(proposal):
        return np.maximum(0,4-np.abs(proposal-b[:,:,1]))/4
    return (utility(new)-utility(old)).astype('f')


def incidence(n,x,y):
    b,k,d=x.shape
    flat=x.reshape(-1,d)
    code=flat//4
    # Count all local comparisons in a dense order by route pair tensor.
    count=np.zeros((b*k,n,n,3),'i2')
    self_pairs=np.zeros((b*k,3),int)
    for i in range(d):
        elapsed=np.zeros(b*k,int)
        for j in range(i+1,min(i+4,d)):
            elapsed+=1+flat[:,j]%4
            lo=np.minimum(code[:,i],code[:,j])
            hi=np.maximum(code[:,i],code[:,j])
            q=np.flatnonzero((lo==hi)&(elapsed<=3))
            self_pairs[q,elapsed[q]-1]+=1
            q=np.flatnonzero((lo!=hi)&(elapsed<=3))
            count[q,lo[q],hi[q],elapsed[q]-1]+=1
    mult=count.sum(3)
    frequency=np.array([(mult==j).sum((1,2))for j in range(1,5)]).T
    extra=(np.diff(np.sort(code),axis=1)>0).sum(1)
    cost=np.abs(y.ravel())
    common=np.column_stack([np.eye(9)[cost],self_pairs*.25,frequency*.25,
                            extra/7,cost*.25-1])
    row,u,v=np.nonzero(mult)
    f=np.column_stack([common[row],count[row,u,v].clip(max=4)*.25,
                       np.eye(5)[np.minimum(mult[row,u,v],5)-1]])
    target=np.ravel_multi_index((row//k,u,v),(b,n,n))
    blink=((flat==flat[:,:1]).all(1)&(flat[:,0]%4==1)).reshape(b,k)
    common=common.reshape(b,k,18)
    clock=(blink[:,:,None]*common).sum(1)/np.maximum(1,blink.sum(1))[:,None]
    return f.astype('f'),target,np.hstack([common.mean(1),clock]).astype('f')


def inference(theta,n,public,ids=None,steps=2):
    feature,index,pub=map(torch.from_numpy,public)
    batch=len(pub)
    def direct(x,name):
        return F.linear(x,theta[name+'.weight'],theta[name+'.bias'])
    def mlp(x,name):
        return direct(F.silu(direct(x,name+'.0')),name+'.2')
    local=mlp(feature,'feature')
    z=torch.index_add(torch.zeros((batch*n*n,16)),0,index,local).reshape(batch,n,n,16)
    c=mlp(pub,'law')
    initial=torch.cat((z+z.transpose(1,2),c[:,None,None,:].expand_as(z)),3)
    state=torch.tanh(direct(initial,'bind'))
    mask=1.-torch.eye(n)
    for _ in range(steps):
        channel=direct(state,'send').tanh().permute(0,3,1,2)*mask
        via=(channel@channel.transpose(2,3)).permute(0,2,3,1)/math.sqrt(n)
        mean=channel.mean(3).transpose(1,2)
        field=mean.unsqueeze(2)+mean.unsqueeze(1)
        state=state+mlp(torch.cat([state,via,field],3),'update')
    e=direct(state,'edge').tanh()[:,:,:,0]*mask
    c=direct(c,'clock').tanh()[:,0]
    if ids is None:
        return e,c
    q=e[np.arange(batch)[:,None],ids[:,:7,0],ids[:,:7,1]]
    return e,c,torch.cat([q,c[:,None]],1)


def matrix(theta,n,public,steps=2):
    weights={k:z.detach().numpy().astype(float)for k,z in theta.items()}
    f,index,h=public
    def linear(z,name):
        return z@weights[name+'.weight'].T+weights[name+'.bias']
    def block(z,name):
        t=linear(z,name+'.0')
        return linear(t/(1+np.exp(-t)),name+'.2')
    law=block(h,'law')
    a=np.zeros((len(h)*n*n,16))
    np.add.at(a,index,block(f,'feature'))
    a=a.reshape(len(h),n,n,16)
    z=np.concatenate([a+a.swapaxes(1,2),np.broadcast_to(law[:,None,None],a.shape)],-1)
    state=np.tanh(linear(z,'bind'))
    mask=1-np.eye(n)
    for _ in range(steps):
        msg=np.tanh(linear(state,'send'))*mask[:,:,None]
        via=np.einsum('bikc,bjkc->bijc',msg,msg)/math.sqrt(n)
        avg=msg.sum(2)/n
        state+=block(np.concatenate([state,via,avg[:,:,None]+avg[:,None]],-1),'update')
    return np.tanh(linear(state,'edge')[...,0])*mask,np.tanh(linear(law,'clock')[:,0])


def prekey(batch,weights):
    n,x,y,ids,words=batch
    public=incidence(n,x,y)
    theta={k:z.detach().requires_grad_(True)for k,z in weights.items()}
    out=inference(theta,n,public,ids)
    key=sha(b''.join(t.tobytes()for t in (x,y,ids,words))+digest(out).encode())
    return key,theta,out[-1],len(public[1])


def gradient(theta,estimate,target,reference,opt,j):
    error=(estimate-torch.from_numpy(target)).square().mean(0)
    require(error.tolist()==reference['loss'],'sample loss')
    objective=error.mean()+.12*error[7]
    grad=torch.autograd.grad(objective,tuple(theta.values()))
    require(digest(grad)==reference['grad'],'gradient')
    # Start with the saved moments, without writing to the checkpoint.
    t=j+1
    rate=.005*(1-.7*j/400)
    nxt=[]
    for old,d,m,v in zip(theta.values(),grad,opt['ma'],opt['sq'],strict=True):
        m1=torch.lerp(m,d,.1)
        v1=torch.addcmul(v*.999,d,d,value=.001)
        den=v1.sqrt()/math.sqrt(1-.999**t)+1e-8
        nxt.append(torch.addcdiv(old.detach(),m1,den,value=-rate/(1-.9**t)))
    require(digest(nxt)==reference['after'],'updated parameters')


def read_scaled(root,prior,h,shuffled):
    obj=json.loads(gzip.decompress((root/f'learn-{shuffled}-{h}.json.gz').read_bytes()))
    require(obj['h']==h and obj['shuffle']==bool(shuffled))
    prior_hashes={}
    all_rows=[]
    models={}
    fees=Counter()
    last=0
    for n,entry in zip(SIZES,obj['history'],strict=True):
        path=prior/f'{h}-{shuffled}-{n}.pt'
        cp=torch.load(path,map_location='cpu',weights_only=True)
        require((cp['h'],cp['shuffle'],cp['n'])==(h,bool(shuffled),n))
        require(len(cp['net'])==len(cp['ma'])==len(cp['sq'])==20)
        require(entry['n']==n and entry['storage']==path.stat().st_size)
        require(entry['sha']==cp['sha']==digest(cp['net'].values()),'weights')
        require(entry['episodes']==n-last and entry['orders']==32*(n-last)
                and entry['moves']==832*(n-last) and len(entry['rows'])*B==n-last)
        prior_hashes[str(n)]=entry['sha']
        all_rows.extend(entry['rows'])
        require(sum((z['rows']for z in cp['history']),[])==all_rows,'saved trajectory')
        require([z['sha']for z in cp['history']]==list(prior_hashes.values()))
        if n:
            require(all_rows[-1]['after']==entry['sha'],'checkpoint boundary')
        require([z['t']for z in all_rows]==list(range(1,n//B+1)))
        for field in ('episodes','orders','moves','storage'):
            fees[field]+=entry[field]
        for label in ('init','cost','write','load','restart_init'):
            if label not in entry:
                continue
            if entry[label]is None:
                require(label=='write' and 'load'in entry)
                fees['missing_writes']+=1
                continue
            measure=entry[label]
            require(measure['kib']>0 and all(measure[f]>=0 and math.isfinite(measure[f])
                    for f in ('wall','cpu')))
            fees['max_kib']=max(fees['max_kib'],measure['kib'])
            fees['cpu']+=measure['cpu']
        models[n//B]=cp
        last=n
    return models,all_rows,dict(sha=prior_hashes,charges=fees)


def check_public(row,n,x,y):
    require(row['routes']==n and row['prefix']==digest([x,y]),'paid prefix')
    require(len(row['loss'])==8 and all(0<=v<=4 for v in row['loss']))
    for k in ('grad','after','before','returns','targets'):
        require(len(bytes.fromhex(row[k]))==32)


def signal_checks(h,j,batch,measure,rows,models):
    n,x,y,ids,test=batch
    check=[]
    for control,lst in enumerate(rows):
        row=lst[j]
        check_public(row,n,x,y)
        if j in models[control]:
            opt=models[control][j]
            key,theta,pred,terms=prekey(batch,opt['net'])
            require(row['before']==key,'commitment')
            check.append((theta,pred,opt,terms))
    # No validation draw has been made at the selected commitment boundaries.
    observed,true=measure()
    goal=returns(observed)
    perm=np.random.default_rng([710214,h,j]).permutation(B)
    for control,lst in enumerate(rows):
        row=lst[j]
        require(row['returns']==digest([observed]),'paired prices')
        actual=goal[perm]if control else goal
        require(row['targets']==digest([actual]),'credit')
        if check:
            theta,pred,opt,terms=check[control]
            gradient(theta,pred,actual,row,opt,j)
    same=np.sort(ids[:,:7],axis=2)
    pair_key=same[:,:,0]*n+same[:,:,1]
    count=Counter(episodes=B,comparisons=B*7,positive=int((true[:,:7]>0).sum()),
                  renew=int((true[:,7]>0).sum()),swapped_episodes=int((perm!=np.arange(B)).sum()),
                  same_permuted_targets=int(np.count_nonzero(goal[perm]==goal)),
                  repeated_pairs=int((np.diff(np.sort(pair_key,axis=1),axis=1)==0).sum()),
                  committed_gradients=len(check),verified_terms=sum(t[3]for t in check),
                  clock_hint_hits=int(((np.abs(y[:,2])<=2)==(true[:,7]>0)).sum()))
    count[f'n{n}']=B
    for label,subset in [('pair',slice(7)),('timing',7)]:
        a,b=goal[:,subset],true[:,subset]
        count[label+'_zero']=int(np.count_nonzero(a==0))
        count[label+'_wrong']=int(np.count_nonzero(a*b<0))
        for tag,mask in [('plus',b>0),('minus',b<0)]:
            count[label+'_'+tag+'_quarters']=int(np.sum(a[mask]*4))
    return count


def expected():
    result={}
    for name,truth in [('same',4),('separate',8),('extend',1),('issue',4)]:
        z=0
        test=np.empty((1,16),int)
        j=0 if name in ('same','separate')else 7
        for a in range(9):
            for b in range(9):
                test[:,::2]=a
                test[:,1::2]=b
                weight=(72 if a==4 else 1)*(72 if b==truth else 1)
                z+=weight*float(returns(test)[0,j])
        result[name]=z/(80*80)
    return result


def public_forward(root,models):
    result={}
    for name in ('plain','pairs','active','rival','star'):
        data=json.loads(gzip.decompress((root/f'buy-{name}.json.gz').read_bytes()))
        require(len(data)==40)
        result[name]={}
        for n in (16,32):
            x=np.array([a['x'][:n]for a in data])
            y=np.array([a['y'][:n]for a in data])
            require(x.shape==(40,n,8) and y.shape==(40,n))
            cue=np.all((x==x[:,:,:1])&(x%4==1),2)
            single=dict(cue_present=int(cue.any(1).sum()),
                        cue_count=int(cue.sum()))
            # The model input is exactly one paid prefix, with no holdout.
            xx,yy=x[3:4],y[3:4]
            public=incidence(24,xx,yy)
            single['prefix']=digest((xx,yy))
            single['incidence']=digest(public)
            for label,theta,steps in [('local',models[0],0),('guide',models[0],2),
                                      ('shuffle',models[1],2)]:
                tensor=inference(theta,24,public,steps=steps)
                ordinary=matrix(theta,24,public,steps)
                error=max(float(np.abs(t.numpy()-m).max())for t,m in zip(tensor,ordinary))
                require(error<1e-5,'double check')
                # A pure renaming of routes commutes with the forecast.
                perm=np.random.default_rng(3921+n).permutation(24)
                renamed=incidence(24,4*perm[xx//4]+xx%4,-yy)
                u,w=matrix(theta,24,renamed,steps)
                require(np.max(np.abs(u[:,perm][:,:,perm]-ordinary[0]))<1e-12
                        and np.max(np.abs(w-ordinary[1]))<1e-12,'permutations')
                single[label]=dict(digest=digest(tensor),max_double_error=error)
            result[name][str(n)]=single
    return result


def audit(root=ROOT,prior=PRIOR):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    groups=[]
    total=Counter()
    deployment=None
    for h in range(8):
        models,rows,summaries=zip(*(read_scaled(root,prior,h,c)for c in range(2)))
        require(models[0][0]['sha']==models[1][0]['sha'],'shared initialization')
        require(rows[0][0]['before']==rows[1][0]['before'],'initial predictions')
        counter=Counter()
        for j in range(400):
            batch,measure=episode(h,j)
            counter.update(signal_checks(h,j,batch,measure,rows,models))
        if h==0:
            deployment=public_forward(root,[z[400]['net']for z in models])
        groups.append(dict(group=h,paid=summaries[0],shuffled=summaries[1],counters=counter))
        total.update(counter)
    return dict(groups=groups,total=total,expected=expected(),inference=deployment)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--root',type=Path,default=ROOT)
    args.add_argument('--prior',type=Path,default=PRIOR)
    opt=args.parse_args()
    print(json.dumps(audit(opt.root,opt.prior),indent=2,sort_keys=True,allow_nan=False))
