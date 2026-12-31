"""Independent forest and sampled score replay for the log writer."""
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement, product
import numpy as np
import torch
from lab.induce import Writer
from rollup.review import rollup_math as m
from rollup.review.rollup_check import sha, same, read

COUNT=96
NAMES=('raw',*m.WINDOWS,*m.BIN)
WEIGHTS=dict(initial=('live',0),after100=('live',5),after1000=('live',50),
             live=('live',500),single=('single',500),shifted=('shifted',500))
ARMS=('flat','correlation',*WEIGHTS)
SAMPLE={(buyer,i,k) for buyer,i,control in [('dense',3,'keep'),('paired',8,'invert'),('active',13,'reroute')]
        for k in (control,'branch','path')}


def models(root,review):
    bank={}
    for name,(mode,step) in WEIGHTS.items():
        state=torch.load(root/('train-'+mode)/f'{step}.pt',map_location='cpu',weights_only=True)
        net=Writer(0 if mode=='single' else 2)
        net.load_state_dict(state,strict=True)
        digest=sha(b''.join(p.detach().numpy().astype('<f4').tobytes() for p in net.parameters()))
        same(digest,review['runs'][mode]['checkpoints'][str(20*step)],'training checkpoint')
        bank[name]=net.eval()
    return bank


@lru_cache(7)
def menu(width):
    rows=[(k,j,j) for k in range(6) for j in range(width)]
    for f in range(6,10):
        pairs=(product(range(width),repeat=2) if f==7
               else combinations_with_replacement(range(width),2))
        rows.extend((f,a,b) for a,b in pairs)
    m.check(len(rows)==(5*width*width+15*width)//2,'action count')
    return np.array(rows,dtype=np.int64)


@lru_cache(1)
def schedule():
    rng=np.random.default_rng(9643210)
    extra=np.arange(COUNT)%6
    rng.shuffle(extra)
    times=np.argsort(rng.random((COUNT,7)),axis=1)[:,:2]
    batches=[]
    repeat=extra.tolist()
    for step in range(7):
        width=7-step
        windows=[i for i,t in enumerate(times) if step in t]
        for temporal,idx in [(True,windows),(False,[] if step==6 else list(range(COUNT)))]:
            if not idx:continue
            g=rng.gumbel(size=(len(idx),len(menu(width))))
            batches.append((width,temporal,idx,g))
    m.check(sum(len(t[2]) for t in batches)==8*COUNT,'schedule')
    return repeat,batches


def legality(forest,width,where,temporal):
    tag,a,b=menu(width).T
    if temporal:
        ok=np.array([[type(node) is int or len(node)==3 for node in forest[j]] for j in where])
        return ok[:,a]&((tag>=1)&(tag<=5))[None,:]
    return np.broadcast_to((tag>=6)&(a!=b),(len(where),len(tag)))


def alternative_rows(x,forest,idx):
    # Re-evaluate roots from scratch on the visible prefix. Each position
    # denotes a separate root, even if two positions have identical syntax.
    roots=np.stack([[m.arithmetic(t,x) for t in forest[i]] for i in idx])
    return torch.from_numpy(roots.astype(np.float32))


def alternatives(t,moves):
    prev=torch.roll(t,1,-1)
    prev[...,0]=0
    lag2=torch.roll(t,2,-1)
    lag2[...,:2]=0
    trail=torch.cat((t[...,:1],t[...,:1],t),-1).unfold(-1,3,1)
    result=[t,prev,t-prev,t+prev+lag2,trail.amin(-1),trail.amax(-1)]
    for k,op in enumerate([torch.add,torch.sub,torch.minimum,torch.maximum],6):
        sub=moves[moves[:,0]==k]
        result.append(op(t[:,sub[:,1]],t[:,sub[:,2]]))
    return torch.cat(result,1)


def avg(x):
    return x.mean((-2,-1))


def cosine(x,y):
    return abs(avg(x*y))/torch.sqrt((avg(x*x)+1.e-5)*(avg(y*y)+1.e-5))


def network(net,moves,z,y):
    # Reconstruct the 58 features without calling the production extractor.
    dx,dy=z.diff(dim=-1),y.diff(dim=-1)
    ax,ay=abs(z),abs(y)
    scale=1+avg(ax)+avg(ay)
    center=lambda a:a-avg(a)[...,None,None]
    def eq(a,b):
        return avg((a==b).float())
    stats=torch.stack([
        cosine(z,y),cosine(center(z),center(y)),cosine(ax,ay),cosine(dx,dy),
        cosine(z[...,:-1],y[...,1:]),cosine(z[...,:-2],y[...,2:]),
        cosine(z[...,1:],y[...,:-1]),torch.maximum(eq(z,y),eq(z,-y)),
        torch.minimum(avg(abs(z-y)),avg(abs(z+y)))/scale,(avg(ax)-avg(ay))/scale,
        avg(z)/scale,torch.log1p(avg(ax))/3,eq(z,0),eq(z==0,y==0),eq(dx,0),eq(dx==0,dy==0)
    ],-1)
    code,a,b=moves.T
    comm=((code==6)|(code==8)|(code==9))[None,:,None]
    u,v=stats[:,a],stats[:,b]
    second=torch.where(comm,(u+v)/2,u)
    third=torch.where(comm,abs(u-v),v)
    one=torch.eye(10)[code].expand(len(z),-1,-1)
    features=torch.cat((stats,second,third,one),-1)
    roles=torch.zeros((len(code),int(a.max())+1))
    positions=torch.arange(len(code))
    roles[positions,a]=roles[positions,b]=1.
    return net(features,roles)


@torch.no_grad()
def scores(name,net,x,y,forest,idx,width):
    if name=='flat':
        return np.zeros((len(idx),len(menu(width))),dtype=np.float32)
    moves=torch.from_numpy(menu(width))
    z=alternatives(alternative_rows(x,forest,idx),moves)
    target=torch.from_numpy(y.astype(np.float32))[None,None,:,:]
    if name=='correlation':
        c=cosine(z,target)
        for d in (1,2):
            c=torch.maximum(c,cosine(z[...,:-d],target[...,d:]))
        return (8*c).numpy()
    return network(net,moves,z,target.expand(len(idx),1,-1,-1)).numpy()


def assemble(forest,idx,width,temporal,accepted):
    ops=menu(width)
    for i,j in zip(idx,accepted,strict=True):
        op,left,right=map(int,ops[j])
        roots=forest[i]
        if temporal:
            roots[left]=[NAMES[op],roots[left]]
        else:
            output=[NAMES[op],roots[left],roots[right]]
            for k in sorted((left,right),reverse=True):
                del roots[k]
            roots.append(output)


def replay(x,y,name,plan,net=None):
    m.check(x.shape==(16,8,6) and y.shape==(16,8),'only early labels')
    repeat,batches=schedule()
    forest=[[*range(6),j] for j in repeat]
    bill=Counter()
    scoring=(name in ('flat','correlation') or net is not None)
    for (width,temporal,idx,noise),receipt in zip(batches,plan,strict=True):
        m.check(all(len(roots)==width for roots in forest),'contemporaneous width')
        mask=legality(forest,width,idx,temporal)
        selected=receipt['chosen']
        m.check(len(selected)==len(idx) and all(type(v) is int and 0<=v<mask.shape[1] for v in selected),
                'action slot')
        m.check(mask[np.arange(len(idx)),selected].all(),'eligibility mask')
        token=receipt['logits']
        m.check(len(token)==64 and bytes.fromhex(token).hex()==token,'forecast digest')
        if scoring:
            value=scores(name,net,x,y,forest,idx,width)
            same(sha(value.astype('<f4').tobytes()),token,'whole logit digest')
            proposal=np.where(mask,noise+value.astype(float)*.5,-np.inf)
            same(proposal.argmax(1).tolist(),selected,'perturbed winner')
            bill.update(replayed_batches=1,replayed_slates=len(idx),replayed_logits=mask.size)
        same(receipt,dict(size=width,window=temporal,rows=len(idx),chosen=selected,
                          total=mask.size,eligible=int(mask.sum()),logits=token),'choice event')
        assemble(forest,idx,width,temporal,selected)
        bill.update(batches=1,slates=len(idx),scored=mask.size,eligible=int(mask.sum()),
                    masked=int((~mask).sum()),windows=len(idx) if temporal else 0)
    seeds=[]
    for nodes,j in zip(forest,repeat,strict=True):
        tree,=nodes
        ids,windows=m.shape(tree)
        m.check(sorted(ids)==sorted([*range(6),j]) and windows==2 and not m.stacked(tree),'tree shape')
        seeds.append(tree)
    return seeds,bill
