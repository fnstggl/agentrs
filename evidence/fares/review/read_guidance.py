"""Standalone construction of the three paid tensors and quantized inference."""
from collections import Counter,defaultdict
from functools import lru_cache
import gzip
import json
import numpy as np
import torch
from torch.nn.functional import linear,silu
if __package__:
    from .read_world import require,sha
else:
    from read_world import require,sha


def public(x,y):
    rows=[]
    pair_ids=[]
    summary=[]
    match=[]
    for w,magnitude in zip(x,np.abs(y),strict=True):
        same=np.zeros(3)
        links=defaultdict(lambda:np.zeros(3))
        times=np.cumsum([1+q%4 for q in w])
        routes=[q//4 for q in w]
        for hi in range(1,len(w)):
            for lo in range(hi-1,-1,-1):
                d=times[hi]-times[lo]
                if d>3:break
                i,j=sorted([routes[lo],routes[hi]])
                if i==j:same[d-1]+=1
                else:links[i,j][d-1]+=1
        histogram=Counter(int(v.sum())for v in links.values())
        shared=np.r_[np.eye(9)[magnitude],same/4,[histogram[k]/4 for k in range(1,5)],
                     (len(set(routes))-1)/7,magnitude/4.-1.]
        summary.append(shared)
        if len(set(routes))==1 and all(q%4==1 for q in w):
            match.append(shared)
        for i,j in sorted(links):
            z=links[i,j]
            rows.append(np.r_[shared,np.minimum(z/4,1.),np.eye(5)[min(int(z.sum()),5)-1]])
            pair_ids.append(24*i+j)
    order=np.array(rows,dtype='f').reshape(-1,26)
    address=np.array(pair_ids,dtype='i8')
    high=np.mean(match,axis=0)if match else np.zeros(18)
    global_input=np.r_[np.mean(summary,axis=0),high][None].astype('f')
    return tuple(torch.from_numpy(t)for t in (order,address,global_input))


@lru_cache(None)
def params(root,prior,h,shuffle,n):
    m=int(shuffle)
    path=prior/f'{h}-{m}-{n}.pt'
    blob=torch.load(path,map_location='cpu',weights_only=True)
    saved=json.loads(gzip.decompress((root/f'learn-{m}-{h}.json.gz').read_bytes()))
    require(saved['h']==blob['h']==h and saved['shuffle']==blob['shuffle']==shuffle and n==blob['n'])
    record,=[row for row in saved['history']if row['n']==n]
    state=blob['net']
    fingerprint=sha(b''.join(w.numpy().tobytes() for w in state.values()))
    require(fingerprint==blob['sha']==record['sha'])
    return state,fingerprint,record['storage']


@torch.inference_mode()
def infer(root,prior,h,facts,shuffle,n,passes):
    data,key,storage=params(root,prior,h,shuffle,n)
    def project(name,v):
        return linear(v,data[name+'.weight'],data[name+'.bias'])
    def stack(name,v):
        return project(name+'.2',silu(project(name+'.0',v)))
    local,ids,context=facts
    u=stack('feature',local)
    c=stack('law',context)
    s=torch.zeros((576,16),dtype=u.dtype)
    s.index_add_(0,ids,u)
    symmetric=s.reshape(1,24,24,16)
    paired=symmetric+symmetric.transpose(1,2)
    h0=torch.cat((paired,c.view(1,1,1,16).expand_as(paired)),3)
    h=torch.tanh(project('bind',h0))
    off=1.-torch.eye(24)
    for _ in range(passes):
        a=torch.tanh(project('send',h)).movedim(-1,1)*off
        gram=(a@a.transpose(-2,-1)).movedim(1,-1)/(24**.5)
        means=a.mean(-1).movedim(1,-1)
        row=means[:,: ,None,:]
        h=h+stack('update',torch.cat((h,gram,row+row.transpose(1,2)),3))
    matrix=(torch.tanh(project('edge',h)[0,:,:,0])*off).numpy()
    timing=torch.tanh(project('clock',c)).item()
    q=np.rint((matrix.astype('f')+matrix.T)*2048).astype('i4')
    require(abs(q).max()<=4096 and not q.diagonal().any()and np.array_equal(q,q.T))
    return q,dict(examples=n,passes=passes,shuffled=shuffle,prior=key,bytes=storage,
                  timing=round(timing*4096),relations=len(ids),messages=4*24**3*passes,
                  value=q.astype('<i2').tobytes().hex(),tensors=[sha(z.numpy().tobytes())for z in facts])
