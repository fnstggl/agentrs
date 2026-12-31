"""Independent paired teaching stream and three-branch optimizer readback."""
from collections import Counter
from pathlib import Path
import gzip
import json
import math
import resource
import time
import numpy as np
import torch
from torch.nn import functional as F
from fares.review.read_guidance import params
from fares.review.read_learn import (clean, digest, inference,
                                     public_orders, require, sha, B, SIZES)
from fares.review.read_world import eligible

I=np.arange(B)[:,None]
BRANCHES=('live','shuffled','blind')


def draw(h,j):
    rng=np.random.default_rng([81521,h,j])
    width=int(rng.integers(3,6))
    n=width*4
    donor=np.argsort(rng.random((B,n)),axis=1)//width
    order=rng.random((B,n))
    shared=rng.random(B)<.5
    donor_home=donor==donor[:,0:1]
    order[shared[:,None]&donor_home]-=1
    priority=order.argsort(axis=1)
    groups=np.empty_like(priority)
    groups[I,priority]=np.arange(n)//width
    require(np.all((groups==groups[:,0:1])[shared]==donor_home[shared]))
    ttl=rng.integers(2,4,B)
    renew=rng.integers(2,size=B)
    sign=(-1)**rng.integers(2,size=(B,1))

    def charges(assign,x,code):
        a=clean(x,assign,ttl,renew)
        damaged=rng.random(a.shape)<.1
        shift=rng.integers(1,9,size=a.shape)
        return code*np.where(damaged,(a+shift)%9,a)

    def slots():
        return np.argsort(rng.random((B,n-1)),axis=1)[:,:8]+1

    source=public_orders(rng,n)
    first=charges(donor,source,sign)
    picked=slots()
    x=public_orders(rng,n)[:,:15].copy()
    x[:,3:11]=np.tile(np.stack([np.full_like(picked,3),picked*4],axis=2),(1,1,4))
    y=charges(groups,x,-sign)
    offered=slots()
    forward=np.stack([np.full_like(offered,3),4*offered],axis=2)
    reverse=np.stack([4*offered+3,np.zeros_like(offered)],axis=2)
    trial=np.tile(np.concatenate((forward,reverse),axis=1),(1,1,4))
    withheld=rng.random(B)<.3
    used=False

    def measure():
        nonlocal used
        require(not used,'validation repeated')
        used=True
        v=charges(groups,trial,-sign)
        # For retrospective calibration only.
        same=groups==groups[:,0:1]
        expected=np.where(same[I,offered],4,8)
        require(np.array_equal(clean(trial,groups,ttl,renew),np.tile(expected,(1,2))))
        return v,(expected,shared,donor_home,same)
    return (n,source,first,withheld,x,y,offered,trial),measure


def subset(values,hide):
    b,n=values.shape
    order=np.argsort(-values[:,1:],axis=1,kind='stable')+1
    mask=np.zeros_like(values,dtype=bool)
    mask[:,0]=True
    mask[np.arange(b)[:,None],order[:,:n//4-1]]=True
    mask[hide]=False
    return mask


def predictors(q,x,y,mask):
    b,n=q.shape
    names=x[:,3:11,1]//4
    # Alternative formulation as a coincidence matrix against the eight
    # tests. All assignments for one meter have distinct names.
    select=names[:,:,None]==np.arange(n)
    tested=select.any(axis=1)
    require(np.all(tested.sum(1)==8))
    magnitude=np.abs(y[:,3:11,None])
    four=(select&(magnitude==4)).any(1)
    eight=(select&(magnitude==8)).any(1)
    fv=np.zeros((b,n,15),dtype=np.float32)
    fv[:,:,0]=tested
    fv[:,:,1]=mask
    fv[:,:,2]=mask.any(1,keepdims=True)
    fv[:,:,3]=tested&mask
    blind=fv.copy()
    fv[:,:,4]=q
    fv[:,:,5]=np.abs(q)
    fv[:,:,6]=four
    fv[:,:,7]=eight
    fv[:,:,8]=np.where(four,1,np.where(eight,-1,0))*np.where(mask,1,-1)
    for t,scope in enumerate((mask,~mask)):
        for idx,v in enumerate((four,eight,tested)):
            fv[:,:,9+3*t+idx]=np.sum(scope&v,axis=1,keepdims=True)/4
    return fv,blind


def targets(old,v):
    # A switch matters only when the new answer directly contradicts the
    # label being predicted. The second target sets its signed advantage.
    trial,reverse=np.split(np.abs(v),2,axis=1)
    value=np.maximum(0,4-np.abs(reverse-4))-np.maximum(0,4-np.abs(reverse-8))
    switched=np.where((old==8)&(trial==4),value,
                      np.where((old==4)&(trial==8),-value,0))
    return np.stack([switched,value],axis=-1).astype('f')*.25


def analytic():
    channel=np.full((9,9),1,dtype=int)+71*np.eye(9,dtype=int)
    z={}
    for truth in (4,8):
        mass=channel[truth,:,None]*channel[truth,None,:]
        pair=np.array([[a,b]for a in range(9) for b in range(9)])
        for initial in (4,8):
            out=targets(np.full((81,1),initial),pair)[:,0].astype(float)
            z[f'{truth}/{initial}']=(mass.ravel()@out/6400).tolist()
    return z


def initialize(h):
    torch.manual_seed(81522+h)
    base=[]
    for a,b in ((15,24),(24,16),(16,2)):
        base.extend(torch.nn.Linear(a,b).parameters())
    w=[z.detach().clone().requires_grad_(True) for z in base*3]
    return w,[torch.zeros_like(z) for z in w],[torch.zeros_like(z) for z in w]


def predict(weights,main,blind):
    outs=[]
    for k,facts in enumerate((main,main,blind)):
        value=torch.from_numpy(facts)
        for j in range(0,6,2):
            lo=6*k+j
            value=F.linear(value,*weights[lo:lo+2])
            value=F.silu(value) if j!=4 else torch.tanh(value)
        outs.append(value)
    return torch.stack(outs)


def incidence(n,x,y):
    # Sort the three candidate time lags along each trajectory, coalesce
    # identical unordered route pairs and count elapsed durations by segment.
    b,k,_=x.shape
    q=x.reshape(-1,8)
    start=np.asarray([j for d in (1,2,3) for j in range(8-d)])
    end=np.asarray([j+d for d in (1,2,3) for j in range(8-d)])
    time=np.cumsum(q%4+1,1)
    width=time[:,end]-time[:,start]
    row,pair=np.nonzero(width<=3)
    u=q[row,start[pair]]//4
    v=q[row,end[pair]]//4
    lag=width[row,pair]-1
    repeat=u==v
    def count(ids):
        return np.bincount(ids,minlength=3*b*k).reshape(-1,3)
    local=count(3*row[repeat]+lag[repeat])
    key=((row*n+np.minimum(u,v))*n+np.maximum(u,v))[~repeat]
    ix=np.argsort(key)
    sorted_key=key[ix]
    begin=np.flatnonzero(np.diff(sorted_key,prepend=-1))
    amount=np.add.reduceat(np.eye(3,dtype=int)[lag[~repeat][ix]],begin,axis=0)
    repeat_count=amount.sum(1)
    source=sorted_key[begin]//(n*n)
    active=np.flatnonzero(repeat_count<=4)
    mix=np.bincount(4*source[active]+repeat_count[active]-1,minlength=b*k*4).reshape(-1,4)
    seen=np.bitwise_or.reduce(1<<(q//4),1)
    unique=np.bitwise_count(seen)
    cost=np.abs(y).ravel()
    basic=np.column_stack([np.eye(9)[cost],local*.25,mix*.25,(unique-1)/7,cost*.25-1])
    detail=np.column_stack((basic[source],np.minimum(4,amount)*.25,
                            np.eye(5)[np.minimum(repeat_count,5)-1]))
    idx=(source//k)*n*n+sorted_key[begin]%(n*n)
    signal=((q[:,0]%4==1)&(q==q[:,:1]).all(1)).reshape(b,k,1)
    basic=basic.reshape(b,k,18)
    clock=(basic*signal).sum(1)/signal.sum(1).clip(min=1)
    return detail.astype('f'),idx,np.column_stack([basic.mean(1),clock]).astype('f')


@torch.no_grad()
def anchor(model,n,x,y):
    return inference(model,n,incidence(n,x,y))[0][:,0].numpy()


def record_before(batch,model,state,row):
    n,source,first,hidden,x,y,offers,words=batch
    donor=anchor(model,n,source,first)
    mask=subset(donor,hidden)
    q=anchor(model,n,x,y)
    full,blind=predictors(q,x,y,mask)
    sel=full[I,offers]
    control=blind[I,offers]
    pred=predict(state[0],sel,control)
    start=np.where(q[I,offers]>0,4,8)
    token=sha(b''.join(a.tobytes() for a in [*batch[1:],mask,donor,q,start])+
              digest([pred]).encode())
    require(row['n']==n and row['pre']==token,'prior commitment')
    return pred,start,mask,sel


def optimization(h,j,state,pred,goal,row):
    perm=np.random.default_rng([81523,h,j]).permutation(B)
    actual=torch.from_numpy(np.stack((goal,goal[perm],goal)))
    require(digest([actual])==row['targets'],'target stack')
    error=(pred-actual).square().mean((1,2))
    require(error.tolist()==row['loss'],'objective')
    w,m,v=state
    diff=torch.autograd.grad(error.sum(),w)
    require(digest(diff)==row['grad'],'credit')
    t=j+1
    step=.008*(1-.75*j/400)/(1-.9**t)
    with torch.no_grad():
        for i,d in enumerate(diff):
            m[i]=torch.lerp(m[i],d,.1)
            v[i]=torch.addcmul(v[i]*.999,d,d,value=.001)
            w[i]=torch.addcdiv(w[i],m[i],v[i].sqrt()/math.sqrt(1-.999**t)+1e-8,
                               value=-step).requires_grad_(True)
    require(digest(w)==row['post'],'update')
    return perm


def diagnostics(batch,diag,reply,goal,pred,base,mask,sel,perm,j,count):
    # These quantities are for retrospective calibration after the update.
    n,_,_,hidden,_,_,_,_=batch
    truth,shared,donor_home,same=diag
    require(np.all(mask.sum(1)==np.where(hidden,0,n//4)))
    require(np.all(mask[:,0]==~hidden))
    require(np.array_equal(sel[:,:,1].astype(bool),mask[I,batch[6]]))
    count.update(examples=B,offers=8*B,shared=int(shared.sum()),withheld=int(hidden.sum()),
                 matched_truth=int((same==donor_home).all(1).sum()),
                 exact_packet=int((mask==donor_home).all(1).sum()),
                 packet_is_home=int((mask==same).all(1).sum()),
                 changed_permutation=int(np.count_nonzero(perm!=np.arange(B))),
                 unchanged_gain=int(np.count_nonzero(goal==goal[perm])),
                 already_tested=int(sel[:,:,0].sum()),prior_wrong=int((truth!=base).sum()),
                 zero_value=int((goal[:,:,0]==0).sum()),
                 positive_value=int((goal[:,:,0]>0).sum()),
                 invalid_trial=int(np.count_nonzero(~np.isin(np.abs(reply[:,:8]),(4,8)))))
    count[f'size_{n}']+=B
    count[f'retested_{n}']+=int(sel[:,:,0].sum())
    for real in (4,8):
        for old in (4,8):
            z=goal[(truth==real)&(base==old)]
            tag=f'{real}/{old}'
            count[tag]+=len(z)
            for u in (0,1):
                count[tag+f'_q{u}']+=int(z[:,u].sum()*4)
    if j>=360:
        # Prequential, last 1,000 episodes of each history. The maximizing
        # candidate is determined by the already committed inquiry output.
        count['tail']+=B
        forecast=pred.detach().numpy()
        for tag,z in zip(BRANCHES,forecast,strict=True):
            i,j0=np.arange(B),z[:,:,0].argmax(1)
            count[tag+'_tail_gain_quarters']+=int(4*goal[i,j0,0].sum())
            count[tag+'_tail_ties']+=int(((z[:,:,0]==z[i,j0,0,None]).sum(1)>1).sum())
            count[tag+'_tail_repeated']+=int(sel[i,j0,0].sum())
            count[tag+'_tail_predicted']+=float(z[i,j0,0].astype(float).sum())
            for c in range(2):
                err=goal[:,:,c].astype(float)-z[:,:,c]
                count[tag+f'_tail_sse{c}']+=float((err**2).sum())
        count['tail_uniform_gain_quarters']+=int(4*goal[:,:,0].sum())


def replay(h,root,prior):
    d=json.loads(gzip.decompress((root/f'choices-{h}.json.gz').read_bytes()))
    theta,token,_=params(root,prior,h,False,10000)
    require(d['h']==h and d['prior']==token)
    state=initialize(h)
    count=Counter()
    fees=Counter()
    def charge(rec):
        eligible(rec)
        fees['cpu']+=rec['cpu']
        fees['peak_kib']=max(fees['peak_kib'],rec['kib'])
    charge(d['start'])
    charge(d['init'])
    checkpoints=[]
    prev=0
    for n,z in zip(SIZES,d['history'],strict=True):
        require(z['n']==n and z['orders']==47*(n-prev) and z['moves']==26*z['orders'])
        require(len(z['rows'])==(n-prev)//B)
        for key in ('cost','write','resume'):
            if key in z:
                charge(z[key])
                fees[key]+=1
        fees['storage']+=z['storage']
        for key in ('orders','moves'):
            fees[key]+=z[key]
        for j,row in enumerate(z['rows'],prev//B):
            require(row['step']==j+1)
            batch,measure=draw(h,j)
            pred,base,mask,sel=record_before(batch,theta,state,row)
            reply,diag=measure()
            require(row['replies']==digest([reply]),'observations')
            goal=targets(base,reply)
            perm=optimization(h,j,state,pred,goal,row)
            diagnostics(batch,diag,reply,goal,pred,base,mask,sel,perm,j,count)
        path=prior/f'choice-{h}-{n}.pt'
        saved=torch.load(path,map_location='cpu',weights_only=True)
        require((saved['h'],saved['n'],path.stat().st_size)==(h,n,z['storage']))
        require(z['sha']==saved['sha']==digest(state[0])==digest(saved['weights'].values()))
        for current,field in zip(state[1:],('a','b')):
            require(digest(current)==digest(saved[field]),'moment mismatch')
        checkpoints.append(dict(n=n,sha=z['sha'],moments=digest([*state[1],*state[2]])))
        prev=n
    return count,dict(h=h,prior=token,cost=fees,checkpoints=checkpoints,rows=prev//B,
                      pre=sha(''.join(r['pre'] for z in d['history'] for r in z['rows']).encode()))


def run(root,prior):
    start=time.process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    totals=Counter()
    histories=[]
    for h in range(8):
        counts,out=replay(h,root,prior)
        totals.update(counts)
        histories.append(out)
    tail=totals['tail']
    forecast={'uniform':totals['tail_uniform_gain_quarters']/(32*tail)}
    for m in BRANCHES:
        forecast[m]=dict(actual=totals[m+'_tail_gain_quarters']/(4*tail),
                         predicted=totals[m+'_tail_predicted']/tail,
                         ties=totals[m+'_tail_ties'],repeat=totals[m+'_tail_repeated'],
                         mse=[totals[m+f'_tail_sse{i}']/(8*tail) for i in range(2)])
    cal={label:dict(mean=mean,obs=[totals[label+f'_q{i}']/(4*totals[label])for i in range(2)])
         for label,mean in analytic().items()}
    return dict(histories=histories,total=totals,calibration=cal,prequential=forecast,
                cpu=time.process_time()-start,rss_kib=resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('fares'))
    ap.add_argument('--prior',type=Path)
    args=ap.parse_args()
    print(json.dumps(run(args.root,args.prior or args.root.parent/'work'/'.cache'/'fares'/'prior'),
                     indent=2,sort_keys=True,allow_nan=False))
