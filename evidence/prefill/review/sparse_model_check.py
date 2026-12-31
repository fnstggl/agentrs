"""Independent sparse deployment choices from calibrated questions and checkpoint tensors."""
from functools import lru_cache
from math import log, isclose, fsum
import numpy as np
import torch
from torch.nn import functional as F
from prefill.review import fields as f, calibration_check as cc

NETS = dict(base=0,short=5,mid=50,live=500,blind=500,individual=500,predictive=500,shuffled=500)


def snapshots(path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models,keys = {},{}
    for arm,step in [*NETS.items(),('threshold',500)]:
        directory = 'effect-live' if arm=='threshold' else 'select-'+('live' if step<500 else arm)
        params = torch.load(path/directory/f'{step}.pt',weights_only=True,map_location='cpu')
        f.check(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in params.values()),
                'parameter tensors')
        models[arm] = params
        keys[arm] = f.sha(b''.join(t.numpy().astype('<f4').tobytes() for t in params.values()))
    return models,keys


@torch.no_grad()
def replay(arm,params,x):
    def block(name,a):
        return F.linear(a,params[name+'.weight'],params[name+'.bias'])

    def two(name,a):
        return block(name+'.2',F.silu(block(name+'.0',a)))

    def message(name,v):
        z = block('edges.'+name+'.message',v)
        t = z.sum(1)
        cooccurrence = torch.einsum('bijd,bikd->bjkd',z,z)
        r = two('edges.'+name+'.read',torch.cat((cooccurrence,t.unsqueeze(2)+t.unsqueeze(1)),dim=-1))
        a = (r.squeeze(-1)-log(6 if name=='writers' else 9)).sigmoid()
        a = a.masked_fill(torch.eye(21,dtype=torch.bool),0.)
        return a/a.sum(-1,keepdim=True).clamp_min(1.)

    if arm=='blind':
        masked = torch.zeros_like(x)
        masked[...,1::7] = x[...,1::7]
        x = masked
    h = F.silu(block('edges.embed.0',x))
    for layer in range(2):
        if arm=='individual':
            a,b = torch.zeros_like(h),torch.zeros_like(h)
        else:
            a = torch.einsum('bij,bjkd->bikd',message('writers',h.transpose(1,2)),h)
            b = torch.einsum('bkj,bijd->bikd',message('readers',h),h)
        h = h+two('edges.update',torch.cat([h,a,b],dim=-1))
    links = two('edges.link',h).squeeze(-1)-log(6)
    update = two('temporal',x).squeeze(-1).sum(dim=1)
    if arm!='individual':
        update = update+update.mean(1,keepdim=True)
    return links[0].numpy(),update[0].numpy()


def masks(edges):
    return [sum(1<<i for i in range(21) if (i,j) in edges) for j in range(21)]


def relation(model):
    s,mode,mask = model
    f.check(type(s) is int and 0<=s<=6 and len(mode)==len(mask)==21
            and all(type(v) is int and v in (0,1) for v in mode)
            and all(type(v) is int and 0<=v<1<<21 for v in mask)
            and (not s or not any(mask)), 'sparse encoding')
    return {(i,j) for j,m in enumerate(mask) for i in range(21) if (m>>i)&1}


def responses(model,words):
    shift,rule,_ = model
    targets = [[] for _ in range(21)]
    for writer,reader in relation(model):
        targets[writer].append(reader)
    out = []
    for w in words:
        f.legal(w)
        state = [0]*21
        trace = []
        for t in w:
            if t<7:
                trace.append(t)
                continue
            if t>=154:
                i = t-154
                v = state[i]
            else:
                i,v = divmod(t-7,7)
                for j in targets[i]:
                    state[j] = min(6,state[j]+v) if rule[j] else v
            trace.append(f.arithmetic((i+shift)%7,trace[-1],v))
        out.append(trace)
    return out


def answer(word,rule,subset):
    j = word[-1]-154
    vals = [t%7 for t in word[1:-2] if t//7-1 in subset]
    z = min(6,sum(vals)) if rule else (vals or [0])[-1]
    return f.arithmetic(j%7,word[-2],z)


def forced(x,target):
    viable,needed = [],[]
    for mode in (0,1):
        possible = True
        plus,minus = set(),set()
        for w,goal in zip(x[2:],target[2:]):
            j = w[-1]-154
            choices = sorted({t//7-1 for t in w[1:-2]})
            successes = []
            for bits in range(1<<len(choices)):
                subset = {i for k,i in enumerate(choices) if bits>>k&1}
                if answer(w,mode,subset)==goal:
                    successes.append(subset)
            if not successes:
                possible = False
                continue
            plus.update((i,j) for i in set.intersection(*successes))
            minus.update((i,j) for i in set(choices)-set.union(*successes))
        needed.append(plus)
        viable.append(possible and not (plus & minus))
    f.check(any(viable),'no locally consistent update')
    return viable,set.intersection(*(p for p,ok in zip(needed,viable) if ok))


def fixed_map(x,target,viable,edges):
    losses = []
    for mode,possible in enumerate(viable):
        cost = [0 if possible else 10**6]*21
        if possible:
            for w,value in zip(x[2:],target[2:]):
                j = w[-1]-154
                subset = {i for i in range(21) if (i,j) in edges}
                cost[j] += abs(value-answer(w,mode,subset))
        losses.append(cost)
    laws = [int(b<a) for a,b in zip(*losses)]
    return [0,laws,masks(edges)],dict(viable=viable,losses=losses)


def classify(a,b):
    accepted = {(i,j) for i in range(21) for j in range(21) if a[i,j]>0}
    return [0,[int(v>0) for v in b],masks(accepted)]


def choose(x,y,states):
    flag = y[0]==5
    target = [6-z if flag else z for z in y]
    shift = [f.arithmetic(i,1,5) for i in range(7)].index(target[1])
    flat = [shift,[0]*21,[0]*21]
    fits = f.final(responses(flat,x))==target
    f.check(not shift or fits,'unexpected shift')
    if fits:
        return {name:flat for name in (*NETS,'threshold','certain')},{},True
    inputs = cc.features(x,y)
    viable,links = forced(x,target)
    old,_ = cc.logits('live',states['threshold'],inputs)
    threshold = {(i,j) for i in range(21) for j in range(21) if old[i,j]>log(6)}
    models,info = {},{}
    for name,edges in (('threshold',threshold),('certain',links)):
        models[name],info[name] = fixed_map(x,target,viable,edges)
    for name in NETS:
        a,b = replay(name,states[name],inputs)
        models[name] = classify(a,b)
        info[name] = [f.sha(v.astype('<f4').tobytes()) for v in (a,b)]
    return models,info,False


@lru_cache(None)
def kernel(law,other,a,b,c,floor):
    """Integrate the two reader states over random keys and submitted ratings."""
    p = np.zeros(49)
    p[0] = 1.
    mat = np.eye(49)*(21-a-b+c)*7
    for i in range(49):
        left,right = divmod(i,7)
        for value in range(7):
            l = min(6,left+value) if law else value
            r = min(6,right+value) if other else value
            mat[i,l*7+right] += a-c
            mat[i,left*7+r] += b-c
            mat[i,l*7+r] += c
    mat /= 147.
    agree = [i for i in range(49) if (i//7)>>floor==(i%7)>>floor]
    terms = []
    for n in range(1,11):
        p = p@mat
        if n in (5,7,9,10):
            terms.append(p[agree].sum())
    return fsum(terms)/4


def prior_masks(model):
    kind,_,w,r = model
    u = [0]*7
    for i,slot in enumerate(w):
        u[slot] += 1<<i
    return int(kind=='total'),[u[j] for j in r] or [0]*21


def check_sample(stats,old,model,scale,x,y):
    # Reconstruct the non-optimizing bank receipt from the earlier matching fitted sample.
    bank = dict(old,initial_quality=None,estimated_quality=None,decision={k:0 for k in old['decision']})
    source = {k:v for k,v in bank.items() if k not in ('survivors','flags','costs','weights')}
    f.check(stats['scale']==scale and stats['source']==source and
            stats['bank_hash']==f.sha(bank) and stats['retained']==len(bank['survivors']),
            'posterior receipt')
    reverse,loss = f.orient(f.final(responses(model,x)),y)
    f.check(stats['flag']==reverse and loss==stats['errors'] and min(loss)==stats['cost']
            and stats['orientation']==(y[0]==5) and (stats['fallback'] or reverse==stats['orientation']),
            'empirical action fit')
    if stats['control']:
        f.check((bank['flat_dominates'] or bank['fallback']) and
                model==[bank['survivors'][0][1],[0]*21,[0]*21], 'partial direct dispatch')
        return
    atoms = [prior_masks(candidate) for candidate in bank['survivors']]
    expected = []
    for j,(law,mask) in enumerate(zip(model[1],model[2])):
        quality = fsum(w*kernel(law,k,mask.bit_count(),s[j].bit_count(),(mask&s[j]).bit_count(),
                                int(j%7==5))
                       for (k,s),w in zip(atoms,bank['weights']))
        value = stats['sampled_best' if j in stats['replaced'] else 'open_best'][j]
        f.check(isclose(quality,value,abs_tol=1.e-10,rel_tol=1.e-10),'reader expectation')
        expected.append(quality)
    f.check(isclose(fsum(expected)/21,stats['estimated_quality'],abs_tol=1.e-10,rel_tol=1.e-10),
            'empirical expectation')
