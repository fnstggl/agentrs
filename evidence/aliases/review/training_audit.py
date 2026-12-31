"""Replay from the sealed practice records. No training or host module imports."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import gzip
import io
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

PAIRS=list(combinations(range(12),2))
L,R=torch.tensor(PAIRS).T.contiguous()
JOIN=torch.zeros(12,66)
JOIN[L,torch.arange(66)]=1.
JOIN[R,torch.arange(66)]=1.
SUPPORT=(6,10,14,20,24)
CHECKS=(0,100,600,3000)
COST=dict(edits=61,readings=32,resets=32,settings=514,tokens=153)


def check(condition,message):
    if not condition:
        raise ValueError(message)


def canonical(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def digest(x):
    return sha256(x).hexdigest()


def unpack(root,label):
    path=root/(label+'.json.gz')
    raw=gzip.decompress(path.read_bytes())
    data=json.loads(raw)
    check(raw==canonical(data),'canonical practice bytes')
    return data,digest(raw),path.stat().st_size


def design():
    bit=np.arange(4096)[:,None] & (1<<np.arange(12))
    f=np.where(bit==0,-1,1)
    out=np.column_stack([np.ones(4096),f]+[f[:,i]*f[:,j] for i,j in PAIRS])
    return torch.tensor(out,dtype=torch.float32)


def dataset(root,label):
    data,identity,stored=unpack(root,label)
    bill=json.loads((root/(label+'-bill.json')).read_bytes())
    check((len(data),identity,stored,COST)==(bill['count'],bill['hash'],bill['size'],bill['each']),
          'tape receipt')
    masks=np.asarray([t[0] for t in data],dtype=np.int64)
    reported=np.asarray([t[1] for t in data],dtype=np.int64)
    check(masks.shape==(len(data),30) and reported.shape==(len(data),32),'tape geometry')
    x=design()[torch.from_numpy(masks)]
    y=torch.tensor(reported[:,2:],dtype=torch.float32)
    check(x.shape==(len(data),30,79),'feature geometry')
    return (x,y),data,identity


def initial():
    # Recreate torch Linear defaults using a private generator.
    g=torch.Generator().manual_seed(532119)
    params={}
    def make(name,width,out=24):
        w=torch.empty(out,width)
        b=torch.empty(out)
        torch.nn.init.kaiming_uniform_(w,a=math.sqrt(5),generator=g)
        lim=1/math.sqrt(width)
        torch.nn.init.uniform_(b,-lim,lim,generator=g)
        params[name+'.weight']=w.requires_grad_()
        params[name+'.bias']=b.requires_grad_()
    for name,d in [('pair',8),('node',28),('center',50),('cross',72),('single',48)]:
        make(name+'.0',d)
        make(name+'.2',24)
    for name in ('edge_out','node_out','offset'):
        make(name,24,1)
    return params


def signature(params):
    return digest(b''.join(p.detach().numpy().tobytes() for p in params.values()))


def forward(p,s):
    def linear(name,a):
        return F.linear(a,p[name+'.weight'],p[name+'.bias'])
    def block(name,*t):
        a=F.silu(linear(name+'.0',torch.cat(t,dim=-1)))
        return F.silu(linear(name+'.2',a))
    baseline,one=s[:,:1],s[:,1:13]
    left,right=one[:,L],one[:,R]
    pairs=block('pair',s[:,13:],left+right,torch.abs(left-right),baseline.expand(-1,66,-1))
    nodes=block('node',one,baseline.expand(-1,12,-1),(JOIN@pairs)/11)
    center=block('center',baseline,pairs.mean(1,keepdim=True),nodes.mean(1,keepdim=True))
    edges=block('cross',pairs,JOIN.T@nodes,center.expand(-1,66,-1))
    singles=block('single',nodes,center.expand(-1,12,-1))
    value=torch.cat((linear('offset',center),linear('node_out',singles),
                     linear('edge_out',edges)),dim=1)
    return torch.tanh(value.squeeze(-1)/2.5)*2.5


def statistics(x,y,k):
    z=x[:,:k]
    # Every support character is ±1, so both sums are exact in float32.
    return torch.stack([z.sum(1),(z*(2*y[:,:k,None]-1)).sum(1)],-1)/torch.tensor(k).float().sqrt()


def criterion(p,x,y,k):
    terms=forward(p,statistics(x,y,k))
    score=torch.bmm(x[:,k:],terms.unsqueeze(-1)).squeeze(-1)
    probability=torch.sigmoid(score)*.875+.0625
    return F.binary_cross_entropy(probability,y[:,k:]),terms


@torch.no_grad()
def held(p,data):
    x,y=data
    loss,terms=criterion(p,x,y,14)
    z=y[:,14:]
    # Use integer contraction for the actual deployment comparator.
    q=np.rint(terms.numpy()*32).astype(np.int64)
    values=np.einsum('bkn,bn->bk',x[:,14:].numpy().astype(np.int64),q)
    pred=values>0
    out=dict(loss=float(loss),bits=z.numel(),target=int(z.sum()),nonzero=int(np.count_nonzero(q)),
             hits=int(np.sum(pred==z.numpy())),hash=signature(p))
    detail=dict(positive=int(pred.sum()),zero_ties=int((values==0).sum()),
                recovered=int(((z.numpy()==1)&pred).sum()),false_positive=int(((z.numpy()==0)&pred).sum()),
                columns_nonzero=[int(np.count_nonzero(u)) for u in (q[:,:1],q[:,1:13],q[:,13:])],
                votes=digest(pred.astype('u1').tobytes()),terms=digest(q.astype('<i8').tobytes()))
    return out,detail


def draw(step,arm):
    n=100 if step<=100 else 1000 if step<=600 else 10000
    rng=np.random.default_rng(step+489001)
    k=int(SUPPORT[int(rng.integers(len(SUPPORT)))])
    rows=rng.integers(0,n,64)
    labels=rows if arm=='true' else (rows+n//2)%n
    return n,k,rows,labels


def adam(p):
    return {key:(torch.zeros_like(a),torch.zeros_like(a)) for key,a in p.items()}


def step_update(p,moments,data,step,arm):
    n,k,ids,targets=draw(step,arm)
    x,y=data
    loss,_=criterion(p,x[ids],y[targets],k)
    deriv=torch.autograd.grad(loss,list(p.values()))
    with torch.no_grad():
        norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(d) for d in deriv]))
        factor=(3/(norm+1.e-6)).clamp_max(1.)
        rate=.002/(1-.9**step)
        scale=math.sqrt(1-.999**step)
        for (key,value),delta in zip(p.items(),deriv,strict=True):
            m,v=moments[key]
            delta.mul_(factor)
            m.lerp_(delta,1.-.9)
            v.mul_(.999).addcmul_(delta,delta,value=1.-.999)
            value.mul_(1-.002*.01)
            value.addcdiv_(m,v.sqrt().div_(scale).add_(1.e-8),value=-rate)
    return [step,n,k,float(loss.detach()),float(norm)]


def resume(source,params,moments):
    # The public 40-update checkpoint preserves model tensors. Reconstruct the
    # moments independently and round-trip them through a fresh byte stream.
    state=dict(model=source if source is not None else params,moments=moments)
    tmp=io.BytesIO()
    torch.save(state,tmp)
    tmp.seek(0)
    clone=torch.load(tmp,map_location='cpu',weights_only=True)
    p={k:v.detach().requires_grad_() for k,v in clone['model'].items()}
    return p,clone['moments']


def check_optimizer(state,p,m):
    group,=state['param_groups']
    check(group['lr']==.002 and group['weight_decay']==.01 and group['betas']==(.9,.999)
          and group['eps']==1.e-8 and not group['amsgrad'] and not group['maximize'],'hyperparameters')
    check(group['params']==list(range(len(p))) and len(state['state'])==len(p),'groups')
    for i,key in enumerate(p):
        v=state['state'][i]
        check(int(v['step'])==3000 and torch.equal(v['exp_avg'],m[key][0])
              and torch.equal(v['exp_avg_sq'],m[key][1]),'optimizer parity '+key)


def parameters_match(expected,p):
    check(list(expected)==list(p) and all(torch.equal(expected[k],p[k]) for k in p),'model tensors')


def arm_check(arm,root,cache,train,check_set,limit=3000):
    record,identity,_=unpack(root,'train-'+arm)
    checks=(0,40,100,600,3000) if arm=='true' else CHECKS
    params=initial()
    moments=adam(params)
    check(record['parameters']==sum(t.numel() for t in params.values()),'parameter count')
    check(record['arm']==arm and record['start']==signature(params),'initialization')
    check(sorted(map(int,record['checks']))==list(checks) and len(record['training'])==3000,'sequence')
    summary={}
    source=None
    model_dir=cache/arm if cache else None
    for step in range(limit+1):
        if step:
            measured=step_update(params,moments,train,step,arm)
            if record['training'][step-1]!=measured:
                raise ValueError(('update disagreement',arm,record['training'][step-1],measured))
        if step in checks:
            result,detail=held(params,check_set)
            check(result==record['checks'][str(step)],'held results '+str(step))
            summary[str(step)]=dict(result,**detail)
            if model_dir:
                state=torch.load(model_dir/f'{step}.pt',map_location='cpu',weights_only=True)
                check(state['arm']==arm and state['step']==step and state['digest']==signature(params),
                      'snapshot identity')
                parameters_match(state['model'],params)
                if step==40:
                    source=state['model']
        if arm=='true' and step==40:
            other,reloaded=resume(source,params,moments)
        if arm=='true' and 40<step<=100:
            second=step_update(other,reloaded,train,step,arm)
            check(measured==second,'resume loss or gradient')
            parameters_match(other,params)
            for key,values in moments.items():
                check(all(torch.equal(a,b) for a,b in zip(values,reloaded[key])),'resume moments')
    if model_dir and limit==3000:
        last=torch.load(model_dir/'last.pt',map_location='cpu',weights_only=True)
        check(last['step']==3000 and last['digest']==signature(params) and last['result']==record,'last')
        parameters_match(last['model'],params)
        check_optimizer(last['opt'],params,moments)
    return dict(report=identity,parameters=record['parameters'],checks=summary,steps=limit,
                final_moments=digest(b''.join(z.detach().numpy().tobytes()
                for v in moments.values() for z in v)),reconstructed_restart=60 if arm=='true' else 0,
                clipped=sum(row[-1]>3 for row in record['training']))


def paid(episode,entry):
    # The source-edit template is exactly the membership bit in both laws.
    # Build the truth by direct flag tests, solely to verify stored noise.
    masks,bits=entry
    check(len(masks)==30 and len(bits)==32 and
          all(type(v) is int and 0<=v<4096 for v in masks) and
          all(type(v) is int and v in (0,1) for v in bits),'practice frame')
    flags=list(range(12))
    world=Random(3100000+episode)
    for right in range(11,0,-1):
        other=world.randrange(right+1)
        flags[other],flags[right]=flags[right],flags[other]
    rule=tuple(sorted((min(a,b),max(a,b),c) for a,b,c in
        [flags[3*i:3*i+3] for i in range(1+episode%3)]))
    proposal=Random(5700000+episode)
    check(masks==[proposal.randrange(4096) for _ in masks],'paid masks')
    terms=[((1<<a)|(1<<b),1<<c) for a,b,c in rule]
    clean=[0,1]+[int(any((x&(p|n))==p for p,n in terms)) for x in masks]
    random=Random(3710000+episode)
    flips=[int(random.random()<.0625) for _ in bits]
    check(bits==[y^f for y,f in zip(clean,flips)],'reported bits')
    return rule,flips


def practice(rows,offset,identity):
    counts=Counter()
    paid_sets=set()
    signatures=[]
    for ix,row in enumerate(rows,offset):
        rule,flips=paid(ix,row)
        key=('Share' if ix%2==0 else 'Subscribe',rule)
        signatures.append(key)
        counts[key[0]]+=1
        counts['clauses_'+str(len(rule))]+=1
        counts['flips']+=sum(flips)
        counts['flips_after_openings']+=sum(flips[2:])
        counts['repeat_masks']+=30-len(set(row[0]))
        counts['suffix_seen_when_14']+=sum(v in row[0][:14] for v in row[0][14:])
        paid_sets.add(tuple(row[0]))
    check(len(paid_sets)==len(rows),'duplicate mask schedule')
    return dict(tape=identity,n=len(rows),counts=counts,
                charges={k:v*len(rows) for k,v in COST.items()}),signatures,paid_sets


def split(source,held):
    original=source[1]
    check(not (source[2]&held[2]),'shared mask schedule')
    known=set(original)
    rules={v for k,v in original}
    info=Counter()
    for key in held[1]:
        name=str(len(key[1]))
        info['seen_rule_'+name]+=int(key[1] in rules)
        info['seen_rule_and_law_'+name]+=int(key in known)
    return dict(train=source[0],held=held[0],shared_identity=info)


def allocation(arm,root,rows):
    report,_,_=unpack(root,'train-'+arm)
    used=set()
    used_labels=set()
    counts={}
    starts=sha256()
    check(len(report['training'])==3000,'training length')
    clocks=report['clocks']
    check([v[0] for v in clocks]==([40] if arm=='true' else [])+list(range(100,3001,100)),
          'clock schedule')
    check(all(c>0 and w>0 and peak>0 for _,c,w,peak in clocks),'resource fields')
    for idx,entry in enumerate(report['training'],1):
        n,k,drawn,answers=draw(idx,arm)
        check(entry[:3]==[idx,n,k] and math.isfinite(entry[3]) and math.isfinite(entry[4]),'batch')
        check(len(drawn)==len(answers)==64 and np.all(drawn<n) and np.all(answers<n),'prefix restriction')
        check((drawn%2==answers%2).all(),'practice mode parity')
        if arm=='shuffle':
            check((drawn%3!=answers%3).all() and (drawn!=answers).all(),'shuffled partners')
        else:
            check(np.array_equal(drawn,answers),'ordinary labels')
        starts.update(canonical([idx,n,k,drawn.tolist(),answers.tolist()]))
        used.update(drawn.tolist())
        used_labels.update(answers.tolist())
        stage=counts.setdefault(str(n),Counter())
        stage.update(steps=1,examples=64,inputs=64*k,targets=64*(30-k))
        stage['k'+str(k)]+=1
        stage['seen_input_ids']=len(used)
        stage['seen_label_ids']=len(used_labels)
        stage['repeated_suffix_masks']+=sum(sum(v in set(rows[j][0][:k]) for v in rows[j][0][k:]) for j in drawn)
    return dict(selections=starts.hexdigest(),usage=counts,stored_cpu=sum(v[1] for v in clocks),
                stored_wall=sum(v[2] for v in clocks),stored_kib=max(v[3] for v in clocks))


def verify_evidence(root):
    a,b=dataset(root,'practice'),dataset(root,'practice-check')
    check(len(a[1])==10000 and len(b[1])==500,'split sizes')
    division=split(practice(a[1],0,a[2]),practice(b[1],20000,b[2]))
    schedule={k:allocation(k,root,a[1]) for k in ('true','shuffle')}
    return dict(split=division,allocation=schedule),a[0],b[0]


def run(root,cache=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base,x,y=verify_evidence(root)
    for mode in ('true','shuffle'):
        base[mode]=arm_check(mode,root,cache,x,y)
    return base


if __name__=='__main__':
    args=list(map(Path,sys.argv[1:]))
    print(canonical(run(*args)).decode())
