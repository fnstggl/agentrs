"""Independent selection replay on the five public context buyer records."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

from aliases.review import pool_audit as a
from aliases.review.pool_audit import N, check, digest
from aliases.review.reference import price

ARMS=('delayed','short','rotated','blind','split')
W=(N+63)//64
LEFT,RIGHT=torch.tensor(list(combinations(range(12),2))).T.contiguous()
INC=((torch.arange(12)[:,None]==LEFT)|(torch.arange(12)[:,None]==RIGHT)).float()


def raw(b):
    return sha256(b).hexdigest()


@lru_cache(1)
def columns():
    lib=a.native()
    p,i=ct.c_void_p,ct.c_int
    lib.activation.argtypes=[p,p]
    lib.activation.restype=None
    lib.advance.argtypes=[p,p,i,i,p,p]
    lib.overlap.argtypes=[p,p,i,p,p]
    lib.ranks.argtypes=[p,i,p,p]
    table=np.empty((4096,W),dtype='u8')
    lib.activation(a.rules().ctypes.data,table.ctypes.data)
    return table


class Packed:
    def __init__(self):
        self.columns=columns()
        self.n=0
        self.rows=np.zeros((2,33,W),dtype='u8')
        self.rows[:,0]=np.iinfo(np.uint64).max
        self.rows[:,0,-1]=(1<<(N-64*(W-1)))-1
        self.freq=np.zeros((2,33),dtype='u4')
        self.controls=[0,0]
        self.observed=[]

    def add(self,w,y):
        check(type(y) is int and y in (0,1) and self.n<32,'reply')
        s=a.signature(w)
        self.observed.append((s,y))
        t=np.asarray([len(s)-4,*s[2:]],dtype='u4')
        check(not a.native().advance(self.rows.ctypes.data,self.columns.ctypes.data,self.n,y,
                                    t.ctypes.data,self.freq.ctypes.data),'mistakes')
        self.n+=1
        check((self.freq.sum(axis=1)==N).all(),'support')
        for k in range(2):
            self.controls[k]+=s[k]^y
        self.signed=[]
        masses=[]
        blocks=[]
        for k,scale in enumerate((2*N,N,1,1)):
            bins=([(self.controls[k],1)] if k<2 else
                  [(e,z) for e,z in enumerate(self.freq[k-2].tolist()) if z])
            sizes=[]
            for sign in (0,1):
                amounts=[z*scale*15**(e if sign else self.n-e) for e,z in bins]
                masses.extend(amounts)
                sizes.append(sum(amounts))
                blocks.extend((k,sign,e,z) for e,z in bins)
            self.signed.append(sizes)
        self.mass=list(map(sum,self.signed))
        self.cumulative=np.cumsum(np.array(masses,float))
        self.blocks=np.array(blocks,dtype='i8')

    def sample(self,rng):
        ids=np.searchsorted(self.cumulative,rng.random(1024)*self.cumulative[-1],side='right')
        g=self.blocks[ids.clip(max=len(self.blocks)-1)]
        out=np.ones((1024,6),dtype='u4')
        out[:,:2]=g[:,:2]
        active=np.flatnonzero(g[:,0]>=2)
        k,_,e,z=g[active].T
        planes=(k-2)*33+e
        rank=rng.integers(z)
        order=np.argsort(planes)
        specs=np.ascontiguousarray(np.column_stack((planes,rank))[order],dtype='u4')
        hit=np.empty(len(active),dtype='u4')
        check(not a.native().ranks(self.rows.ctypes.data,len(active),specs.ctypes.data,hit.ctypes.data),
              'conditional offsets')
        out[active[order],2:]=a.rules()[hit]
        return out

    def split(self,masks,reverse):
        buf=np.ascontiguousarray(masks,dtype='u4')
        check(buf.shape==(256,),'slate')
        out=np.empty((256,2,self.n+1),dtype='u4')
        check(not a.native().overlap(self.rows.ctypes.data,self.columns.ctypes.data,self.n,
                                    buf.ctypes.data,out.ctypes.data),'intersections')
        delta=[15**(self.n-e)-15**e for e in range(self.n+1)]
        base=sum(v[1] for v in self.signed)
        vals=[base+sum(dt*c for law in both[int(reverse):] for dt,c in zip(delta,law,strict=True))
              for both in out.tolist()]
        check(0<=min(vals)<=max(vals)<=sum(self.mass),'total')
        return vals


def evidence(obs,k,sign):
    result=[]
    for s,y in obs:
        m=len(s)-4
        for j,mask in enumerate(s[4:]):
            diff=0
            for b in range(1<<m):
                if b>>j&1:
                    continue
                high=(s[k]>>(b+(1<<j)))&1
                low=(s[k]>>b)&1
                t=b.bit_count()
                diff+=(high-low)*1695**t*2401**(m-1-t)
            if diff:
                influence=diff/4096**(m-1)
                result.append([mask,(2*(sign^y)-1)*(1 if diff>0 else -1),influence**2])
    return result


def characters(masks):
    bit=((masks[...,None]>>torch.arange(12))&1).float()*2-1
    return torch.cat((bit[...,:1]*0+1,bit,bit[...,LEFT]*bit[...,RIGHT]),-1)


def linear(state,name,x):
    return F.linear(x,state[name+'.weight'],state[name+'.bias'])


def network(state,raw_values):
    def layers(name,*args):
        t=torch.cat(args,-1)
        for i in ('0','2'):
            t=F.silu(linear(state,name+'.'+i,t))
        return t
    const,node,pairs=raw_values.split([1,12,66],1)
    u,v=node[:,LEFT],node[:,RIGHT]
    edge=layers('pair',pairs,u+v,abs(u-v),const.expand(-1,66,-1))
    flag=layers('node',node,const.expand(-1,12,-1),INC@edge/11)
    global_=layers('center',const,edge.mean(1,keepdim=True),flag.mean(1,keepdim=True))
    parts=(global_,layers('single',flag,global_.expand(-1,12,-1)),
           layers('cross',edge,INC.T@flag,global_.expand(-1,66,-1)))
    logits=torch.cat([linear(state,name,part) for name,part in
                      zip(('offset','node_out','edge_out'),parts,strict=True)],1)
    return (2.5*torch.tanh(logits/2.5)).squeeze(-1)


def branch(writer,obs,masks):
    design=characters(torch.tensor(masks)[None])
    total=torch.zeros(1,79,2)
    count=torch.zeros(1)
    if obs:
        s,y,z=torch.tensor(obs,dtype=torch.float32).T
        h=characters(s.long())
        total[0,:,0]=(h*z[:,None]).sum(0)
        total[0,:,1]=(h*(y*z)[:,None]).sum(0)
        count[0]=z.sum()
    old=network(writer,total/count.clamp_min(1).sqrt())[:,None].expand_as(design)
    changes=[torch.stack([design,v],-1) for v in (design,-design)]
    plus,minus=[network(writer,((d+total[:,None])/(count+1).sqrt()).reshape(-1,79,2))
                .reshape(1,256,79) for d in changes]
    chance=.0625+.875*torch.sigmoid((old*design).sum(-1))
    cov=[design[:,:,1:13].mean(-1),chance,chance*(1-chance),(count/30).expand_as(chance)]
    for v in (old,plus,minus,plus-minus):
        cov.append(v[:,:,0])
        for region in (slice(1,13),slice(13,None)):
            block=v[:,:,region]
            cov.extend(((block*design[:,:,region]).sum(-1),block.sum(-1),
                        torch.sqrt((block*block).sum(-1)),abs(block).amax(-1)))
    for d in (plus-old,minus-old):
        cov.extend(((d*d).sum(-1),(d*old).sum(-1)))
    return torch.stack(cov,-1),chance[0],(old,plus,minus)


def score(control,x):
    x=((x-control['center'])/control['scale']).clamp(-6,6)
    if control['arm']=='blind':
        x[...,1:]=0
    for layer in (0,2,4):
        x=linear(control['model'],'mlp.'+str(layer),x)
        if layer<4:
            x=F.silu(x)
    s=x[0,:,0]/100
    return s-s.mean()


def load(folder,models):
    def state(path):
        d=torch.load(path,map_location='cpu',weights_only=True)
        return d,raw(b''.join(t.numpy().tobytes() for t in d['model'].values()))
    def gz(name):
        return json.loads(gzip.decompress((folder/name).read_bytes()))
    writer,h=state(models/'true/3000.pt')
    check(h==writer['digest']==gz('train-true.json.gz')['checks']['3000']['hash'],'writer')
    policies={}
    hashes={'writer':h}
    with np.load(models/'credit/practice.npz',allow_pickle=False) as f:
        v=torch.tensor(f['v'])
    mean=v.mean((0,1))
    std=v.std((0,1)).clamp_min(.01)
    check(v.shape==(10000,10,44),'practice shapes')
    for rec in gz('preferences.json.gz'):
        arm=rec['arm']
        p,h=state(models/('credit/'+arm+'.pt'))
        check(p['arm']==arm and p['step']==2000 and p['hash']==h==rec['hash'],'scorer')
        check(torch.equal(mean,p['center']) and torch.equal(std,p['scale']),'normalization')
        hashes[arm]=h
        policies[arm]=p
    check(set(policies)==set(ARMS)-{'split'},'variants')
    return writer['model'],policies,hashes


def slate(n):
    gen=np.random.default_rng(440100+n)
    return gen.choice(np.arange(1,4095),256,replace=False),gen


def ask(mask,reverse):
    return [[1,0,int(mask)],[int(reverse),1],[int(not reverse)]]


def early(post,arm,writer,policies,stats):
    m2,m3=post.mass[2:]
    reverse=post.n in (9,13) and 10*min(m2,m3)>=m2+m3
    law=2+int(m3>m2)
    a0,a1=post.signed[law]
    sign=int(a1>a0)
    obs=evidence(post.observed,law,sign)
    masks,_=slate(post.n)
    v,p,terms=branch(writer,obs,masks)
    stats['reversed']+=int(reverse)
    stats['reverse_subscribe']+=int(reverse and law==2)
    stats['negative']+=sign
    stats['no_usable_evidence']+=int(not obs)
    stats['orientation_vs_joint_mode']+=int(max(post.mass[:2])>max(m2,m3))
    if arm=='split':
        vals=post.split(masks,reverse)
        total=sum(post.mass)
        gap=[abs(total-2*z) for z in vals]
        j=gap.index(min(gap))
        hit=vals[j]/total
        merit=digest(vals)
        gain=None
        ties=gap.count(gap[j])
    else:
        scores=score(policies[arm],v)
        j=int(torch.argmax(scores))
        gain=float(scores[j])
        merit=raw(scores.numpy().tobytes())
        hit=.0625 if reverse and law==2 else float(p[j])
        if sign:
            hit=1-hit
        ties=int((scores==scores[j]).sum())
    stats['early_ties']+=int(ties>1)
    q=int(masks[j])
    return ask(q,reverse),dict(index=j,mask=q,reverse=reverse,mode=law,sign=sign,
               conditional=hit,estimate=gain,merits=merit,writer_probability=float(p[j]),
               evidence=digest(obs),proposals=[(t[0,j]*32).round().long().tolist() for t in terms],
               menu=raw(masks.tobytes()),offers=256)


@lru_cache(None)
def later_menu(n):
    vals,_=slate(n)
    words=[[[0]],[[0,1],[1,0,0],[1]]]+[ask(m,rev) for rev in (False,True) for m in vals]
    return words,digest(words),a.encode(words)


def late(post,stats):
    _,rng=slate(post.n)
    worlds=post.sample(rng)
    words,menu,codes=later_menu(post.n)
    votes=a.predictions(worlds,codes).sum(1,dtype=np.int32)
    gap=np.abs(512-votes)
    j=int(np.argmin(gap))
    stats['late_ties']+=int((gap==gap[j]).sum()>1)
    stats['late_flat']+=int(gap.min()==512)
    return words[j],dict(index=j,p=float(votes[j]/1024),offers=514,menu=menu,
                         draws=raw(worlds.tobytes()))


def same(actual,expect,location):
    if digest(actual)!=digest(expect):
        bad=[k for k in sorted(set(actual)|set(expect))
             if k not in actual or k not in expect or digest(actual[k])!=digest(expect[k])]
        raise ValueError(f'{location} {bad} actual {str(actual.get(bad[0]))[:120]} '
                         f'expected {str(expect.get(bad[0]))[:120]}')


def replay(record,start,arm,writer,policies,stats):
    d=record['data']
    x,y,events=d['x'],d['y'],d['events']
    check(record['buyer']==arm and (record['g'],record['k'])==(start['g'],start['k']),'join')
    check(len(x)==len(y)==len(events)==32 and d['hash']==digest([x,y]),'purchase digest')
    check(d['prices']=={str(n):price(x[:n]) for n in (16,32)},'bill')
    check(d['work']==dict(early_options=2560,late_cells=16*514*1024,
                           rule_evaluations=64*N,writer_rows=5130),'work')
    post=Packed()
    pooled=start['data']
    check(x[:6]==pooled['x'][:6] and y[:6]==pooled['y'][:6],'common six')
    for n in range(32):
        where=(record['g'],record['k'],arm,n+1)
        if n<6:
            word=pooled['x'][n]
            info={k:v for k,v in pooled['events'][n].items()
                  if k not in ('mode_mass','evidence','prefix') and not (k=='code' and n<2)}
        elif n<16:
            word,info=early(post,arm,writer,policies,stats)
        else:
            word,info=late(post,stats)
        check(word==x[n],f'{where} choice')
        info['prefix']=digest([x[:n],y[:n],word])
        post.add(word,y[n])
        info['mass']=post.mass
        same(events[n],info,where)
        stats['prefixes']+=1
    stats['cases']+=1


@torch.no_grad()
def audit(folder,models):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    writer,policies,hashes=load(folder,models)
    starts=a.read(folder,'tapes','pooled')
    check(len({(d['g'],d['k']) for d in starts})==40,'distinct cases')
    out={}
    for arm in ARMS:
        stats=Counter()
        records=a.read(folder,'tapes',arm)
        for record,start in zip(records,starts,strict=True):
            replay(record,start,arm,writer,policies,stats)
        stats['events_hash']=digest([r['data']['events'] for r in records])
        out[arm]=dict(stats)
        print(arm,'checked',file=sys.stderr,flush=True)
    return dict(per_arm=out,weights=hashes,pooled_openings=200*6,early=200*10,
                exact_splits=400,learned_scores=1600*256,late=200*16,
                posterior_worlds=3200*1024,posterior_vote_cells=3200*1024*514)


if __name__=='__main__':
    print(json.dumps(audit(a.ROOT,Path(sys.argv[1])),sort_keys=True,indent=2))
