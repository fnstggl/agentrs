"""Reconstruct proposal features, frozen network outputs and diagnostic squared errors."""
from itertools import combinations
from math import exp, fsum, isclose, log
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import fields as f
else:
    import fields as f


STEPS = {'base':0,'short':5,'mid':50,'live':500,'blind':500,'individual':500,'shuffled':500}


def snapshots(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parameters,keys = {},{}
    for arm,step in STEPS.items():
        mode = 'live' if step<500 else arm
        path = root/('effect-'+mode)/f'{step}.pt'
        state = torch.load(path,map_location='cpu',weights_only=True)
        f.check(all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in state.values()),
                'checkpoint precision')
        parameters[arm] = state
        keys[arm] = f.sha(b''.join(v.numpy().astype('<f4').tobytes() for v in state.values()))
    return parameters,keys


def features(x,y):
    """Enumerate distinct linked writers directly, sharing a bit across repeated writes."""
    a = np.zeros((21,21,2,7))
    prob = 1/7
    for word,signed in zip(x[2:],y[2:]):
        reader = word[-1]-154
        items = [(t//7-1,t%7) for t in word[1:-2]]
        keys = list(dict.fromkeys(i for i,v in items))
        target = 6-signed if y[0]==5 else signed
        for m in (0,1):
            mass = np.zeros((len(keys),2))
            for mask in range(1<<len(keys)):
                subset = {i for b,i in enumerate(keys) if mask>>b&1}
                values = [v for i,v in items if i in subset]
                z = min(sum(values),6) if m else (values or [0])[-1]
                if f.arithmetic(reader%7,word[-2],z)==target:
                    p = np.prod([prob if i in subset else 1-prob for i in keys])
                    for j,i in enumerate(keys):
                        mass[j,int(i in subset)] += p
            for writer,(miss,hit) in zip(keys,mass):
                normal = miss+hit
                odds = (hit/prob+1e-10)/(miss/(1-prob)+1e-10)
                a[writer,reader,m] += (max(-6,min(6,log(odds))),1,hit>0 and miss==0,
                                      miss>0 and hit==0,normal==0,max(-12,log(normal+1e-10)),
                                      hit/normal if normal else 0)
    a /= (6,2,1,1,1,6,1)
    return torch.from_numpy(np.clip(a.reshape(1,21,21,14),-3,3).astype('f4'))


@torch.no_grad()
def logits(arm,state,feat):
    def affine(block,x):
        return F.linear(x,state[block+'.weight'],state[block+'.bias'])
    def predict(block,x):
        return affine(block+'.2',F.silu(affine(block+'.0',x)))
    def relation(side,x):
        if arm=='individual':
            x = torch.zeros_like(x)
        v = affine(side+'.message',x)
        total = v.sum(dim=1)
        product = torch.einsum('bsjd,bskd->bjkd',v,v)
        pair = torch.cat((product,total.unsqueeze(2)+total.unsqueeze(1)),dim=-1)
        return predict(side+'.read',pair).squeeze(-1) - log(9 if side=='readers' else 6)
    def weights(x):
        out = x.sigmoid().masked_fill(torch.eye(21,dtype=torch.bool),0.)
        return out/out.sum(-1,keepdim=True).clamp_min(1.)
    if arm=='blind':
        view = torch.zeros_like(feat)
        view[...,1::7] = feat[...,1::7]
        feat = view
    z = F.silu(affine('embed.0',feat))
    for _ in range(2):
        if arm=='individual':
            wmsg,rmsg = torch.zeros_like(z),torch.zeros_like(z)
        else:
            w = weights(relation('writers',z.transpose(1,2)))
            r = weights(relation('readers',z))
            wmsg = torch.einsum('bij,bjkd->bikd',w,z)
            rmsg = torch.einsum('bkj,bijd->bikd',r,z)
        z = z+predict('update',torch.cat((z,wmsg,rmsg),dim=-1))
    m = predict('link',z).squeeze(-1)-log(6)
    a = (m[0].double()+log(6)).clamp(-10,10).numpy()
    b = (relation('readers',z)[0].double()+log(9)).clamp(-10,10).numpy()
    if arm=='individual':
        b[:] = 0.
    return a,b


def rollup(logits,base,positive,edges):
    p = [1/(1+base*exp(-logits[e])) for e in edges]
    actual = [int(e in positive) for e in edges]
    return [len(edges),sum(actual),fsum(p),fsum((a-v)**2 for a,v in zip(actual,p))]


def check(data,models,x,y,spec,lock):
    seen = {(t//7-1,q[-1]-154) for q in x[2:] for t in q[1:-2]}
    all_edges = {(i,j) for i in range(21) for j in range(21)}
    actual = {(i,j) for i,readers in enumerate(f.layout(spec)) for j in readers}
    pairs = set(combinations(range(21),2))
    same = {(i,j) for i,j in pairs if spec[0]!='flat' and spec[3][i]==spec[3][j]}
    inputs = features(x,y)
    f.check(set(data)==set(models)==set(lock['forecast']),'calibration arms')
    for arm,m in models.items():
        a,b = logits(arm,m,inputs)
        f.check([f.sha(z.astype('<f8').tobytes()) for z in (a,b)]==lock['forecast'][arm],
                'forecast '+arm)
        want = dict(seen=rollup(a,6,actual,seen),missing=rollup(a,6,actual,all_edges-seen),
                    shared=rollup(b,9,same,pairs))
        f.check(set(want)==set(data[arm]),'calibration slices')
        for k,expected in want.items():
            row = data[arm][k]
            f.check(row[:2]==expected[:2] and len(row)==4 and all(
                    isclose(v,w,abs_tol=1e-11,rel_tol=1e-12)
                    for v,w in zip(row[2:],expected[2:])), 'calibration error')
