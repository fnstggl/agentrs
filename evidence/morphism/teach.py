"""Counterfactual edit credit. Train on observations only with CPU tensor operations."""
import io
from pathlib import Path
import json
import resource
import sys
from time import process_time,monotonic
import numpy as np
import torch
from torch import nn
from lab.patch_editor import examples
from lab.graph import check
from work.route import atomic,canonical,digest,commit_once
from work.teach import hash_model
from .practice import experience,GROUPS

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
BUDGETS=(0,100,1000,10000)
MODES=('delayed','immediate','shuffle')
SOURCE=digest(b''.join(Path(p).read_bytes() for p in (
    'lab/patch_editor.py','morphism/practice.py','morphism/teach.py')))


class Credit(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(32,64),nn.Tanh(),nn.Linear(64,32),nn.SiLU())
        self.predict=nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))

    def forward(self,x,member,counts):
        z=self.encode(x)
        context=torch.zeros((len(counts),32),dtype=z.dtype).index_add(0,member,z)
        return self.predict(torch.cat([z,(context/counts[:,None])[member]],1)).flatten()

    @torch.no_grad()
    def score(self,features,parents):
        _,ids,n=np.unique(parents,return_inverse=True,return_counts=True)
        return self(torch.from_numpy(features),torch.from_numpy(ids),torch.from_numpy(n)).numpy()


def gather(h,start,end):
    t,w=process_time(),monotonic()
    sizes=[]
    feats=[]
    labels=[]
    counts=np.zeros(6,np.int64)
    word_hash=[]
    for j in range(start,end):
        episode=experience(h,j)
        _,rows,utility=episode
        word_hash.append(digest(canonical(episode)))
        item,stats=examples(*episode)
        counts+=np.array([len(rows),len(utility),sum(len(w) for w,y in rows+utility),
             sum(len(y) for w,y in rows+utility),stats['first'],stats['second']])
        sizes.append(stats['first'])
        if item:
            feats.append(item[0])
            labels.append(item[1])
    return dict(features=np.vstack(feats),labels=np.vstack(labels),sizes=np.array(sizes),
        counts=counts,hash=digest(canonical(word_hash)),cpu=process_time()-t,wall=monotonic()-w)


def block(h,a,b):
    f=TMP/f'credit-{h}-{a}-{b}.npz'
    if not f.exists():
        buf=io.BytesIO()
        np.savez(buf,**gather(h,a,b),source=SOURCE)
        atomic(f,buf.getvalue())
    with np.load(f,allow_pickle=False) as raw:
        check(str(raw['source'])==SOURCE)
        result={k:raw[k] for k in raw.files}
    return result


def minibatches(data,seed):
    x=torch.from_numpy(data['features'])
    y=torch.from_numpy(data['labels'])
    sizes=data['sizes']
    offsets=np.r_[0,sizes.cumsum()]
    perm=np.arange(len(y))
    # Rotate full paired returns among siblings, leaving their feature
    # vectors and the distribution of utilities within each trial intact.
    for a,b in zip(offsets,offsets[1:]):
        if b-a>1:
            perm[a:b]=np.roll(perm[a:b],1)
    scrambled=y[perm]
    for left in range(0,len(sizes),32):
        right=min(len(sizes),left+32)
        lo,hi=offsets[left],offsets[right]
        if hi==lo:
            continue
        n=sizes[left:right]
        n=n[n>0]
        ids=np.repeat(np.arange(len(n)),n)
        yield x[lo:hi],y[lo:hi],scrambled[lo:hi],torch.from_numpy(ids),torch.from_numpy(n)


@torch.no_grad()
def assess(net,validation):
    totals=np.zeros(6)
    for x,y,_,i,n in minibatches(validation,0):
        score=net(x,i,n)
        for s,v in zip(score.split(n.tolist()),y.split(n.tolist())):
            choice=int(s.argmax())
            totals+=np.array([1,float(v[choice,0]),float(v[choice,1]),float(v[:,1].max()),
                         float(v[:,1].mean()),float((s-v[:,1]).square().mean())])
    return totals.tolist()


def gradient(net,b):
    x,y,_,member,n=b
    test=Credit().double()
    test.load_state_dict(net.state_dict())
    def value():
        return (test(x.double(),member,n)-y[:,1].double()).square().mean()
    value().backward()
    param=test.encode[0].weight
    index=int(param.grad.abs().argmax())
    result=float(param.grad.flatten()[index])
    with torch.no_grad():
        p=param.flatten()
        orig=float(p[index])
        p[index]=orig+1.e-5
        high=float(value())
        p[index]=orig-1.e-5
        low=float(value())
    approx=(high-low)/2.e-5
    check(abs(result)>1.e-9 and abs(result-approx)<1.e-7)
    return [result,approx]


def filename(h,mode,n):
    return TMP/f'editor-{h}-{mode}-{n}.pt'


def load(h,mode='delayed',n=10000):
    b=torch.load(filename(h,mode,n),weights_only=True,map_location='cpu')
    check(b['metrics']['source']==SOURCE)
    net=Credit()
    net.load_state_dict(b['model'])
    check(hash_model(net)==b['metrics']['model'])
    return net.eval()


def train(h,stop=10000):
    check(h in GROUPS and stop in BUDGETS)
    TMP.mkdir(exist_ok=True)
    val=block(h,20000,20256)
    start=0
    for end in BUDGETS:
        if end>stop:
            break
        d=block(h,start,end) if end else None
        for mode in MODES:
            path=filename(h,mode,end)
            if path.exists():
                load(h,mode,end)
                saved=torch.load(path,weights_only=True)
                stats=saved['metrics']
            else:
                t,w=process_time(),monotonic()
                torch.manual_seed(68015+h)
                net=Credit()
                opt=torch.optim.AdamW(net.parameters(),lr=.003)
                losses=[]
                if d:
                    init=torch.load(filename(h,mode,start),weights_only=True)
                    net.load_state_dict(init['model'])
                    opt.load_state_dict(init['optimizer'])
                    check(hash_model(net)==init['metrics']['model'])
                    for x,y,shuffled,member,n in minibatches(d,h):
                        opt.zero_grad()
                        score=net(x,member,n)
                        target=(shuffled if mode=='shuffle' else y)[:,int(mode!='immediate')]
                        # Equal weight to all nonempty slates.
                        loss=((score-target).square()/n[member]).sum()/len(n)
                        loss.backward()
                        norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
                        check(bool(torch.isfinite(norm)))
                        opt.step()
                        losses.append([float(loss.detach()),float(norm)])
                stats=dict(group=h,mode=mode,start=start,end=end,source=SOURCE,
                     model=hash_model(net),validation=assess(net,val),val_hash=str(val['hash']),
                     val_counts=val['counts'].tolist(),val_cpu=float(val['cpu']),
                     gradient=gradient(net,next(minibatches(val,h))) if end==0 else None,
                     training=np.mean(losses,0).tolist() if losses else None,batches=len(losses),
                     cpu=process_time()-t,wall=monotonic()-w,peak=resource.getrusage(0).ru_maxrss)
                if d:
                    stats.update(data=str(d['hash']),counts=d['counts'].tolist(),
                       gather=float(d['cpu']),empty=int((d['sizes']==0).sum()),
                       slate=digest(d['features'].tobytes()+d['labels'].tobytes()+d['sizes'].tobytes()))
                buf=io.BytesIO()
                torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),metrics=stats),buf)
                atomic(path,buf.getvalue())
            commit_once(path.with_suffix('.json'),canonical(stats))
            print(h,mode,end,stats['validation'],flush=True)
        start=end


if __name__=='__main__':
    for h in map(int,sys.argv[2:]):
        train(h,int(sys.argv[1]))
