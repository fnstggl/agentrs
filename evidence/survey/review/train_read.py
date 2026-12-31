"""Functional CPU readback of the saved conditional spatial updater. No production imports."""
from collections import Counter
from io import BytesIO
import math
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
if __package__:
    from . import practice_read as rd
else:
    import practice_read as rd

NAMES = ('start.weight','start.bias','mix.weight','mix.bias','end.weight','end.bias')
LEVELS = (0,100,1000,10000)


def tensors(g,width=16):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(819023+g)
    params = []
    for a,b,h in [(2,width,1),(width+2,width,3),(width,1,1)]:
        bound = 1/math.sqrt(a*h*h)
        params.extend([torch.empty((b,a,h,h)).uniform_(-bound,bound),
                       torch.empty((b,)).uniform_(-bound,bound)])
    return [p.requires_grad_() for p in params]


def commitment(params):
    weights = dict(zip(NAMES,params))
    return rd.digest(b''.join(k.encode()+weights[k].detach().numpy().tobytes() for k in sorted(NAMES)))


def saved(folder, level):
    with np.load(folder/f'{level}.npz',allow_pickle=False) as w:
        rd.check(set(w.files)==set(NAMES),'parameter membership')
        p = [torch.from_numpy(w[k]) for k in NAMES]
    rd.check((folder/f'{level}.sha').read_text()==commitment(p)
             and all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in p),'weight lock')
    return p


def forward(w, x, steps=3):
    visible = torch.stack((x,torch.abs(x)),dim=1)
    h = F.silu(torch.conv2d(visible,w[0],w[1]))
    for _ in range(steps):
        state = F.pad(torch.cat((h,visible),dim=1),(1,1,1,1),mode='circular')
        h = F.silu(torch.conv2d(state,w[2],w[3])+h*.5)
    return torch.conv2d(h,w[4],w[5]).squeeze(1)


def objective(v, b):
    keep = b.abs().bool()
    return F.softplus(-b[keep]*v[keep]).mean()


@torch.no_grad()
def grade(w,x,b,steps=3,*,blind=None):
    margin = .5*(forward(w,x,steps)-forward(w,-x,steps))
    if blind is not None:
        rd.check(torch.count_nonzero(margin[blind]).item()==0,"orientation tie")
    return dict(size=int(b.count_nonzero()),hits=int((margin*b>0).sum()),ce=float(objective(margin,b)),
                logits=rd.digest(margin.numpy().tobytes()))


def batch(root,g,i):
    x,b,info = rd.paid(root,g,i)
    return torch.tensor(x,dtype=torch.float32), torch.tensor(b,dtype=torch.float32),info


def update(w,m,v,t,x,y,steps=3,lr=.002):
    loss = objective(forward(w,x,steps),y)
    grads = torch.autograd.grad(loss,w)
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(d) for d in grads]))
    factor = torch.minimum(torch.tensor(1.),2./(norm+1.e-6))
    with torch.no_grad():
        for p,first,second,g in zip(w,m,v,grads):
            d = g*factor
            first.lerp_(d,1-.9)
            second.mul_(.999).addcmul_(d,d,value=1-.999)
            divisor = second.sqrt()/math.sqrt(1-.999**t)
            p.addcdiv_(first,divisor+1.e-8,value=-lr/(1-.9**t))
    return float(loss.detach()),float(norm)


def stop(w,m,v,n):
    buf = BytesIO()
    torch.save(([q.detach() for q in w],m,v,n),buf)
    buf.seek(0)
    ww,mm,vv,t = torch.load(buf,map_location='cpu',weights_only=True)
    return [q.requires_grad_() for q in ww],mm,vv,t


def path(root,kind,g,records,blocks=10,interrupted=True,public=None):
    folder = root/f'{kind}-{g}'
    w = tensors(g)
    first = [torch.zeros_like(p) for p in w]
    second = [torch.zeros_like(p) for p in w]
    result = {'0':commitment(w)}
    def expected(level):
        if public is not None:
            return public['hashes'][str(level)]
        return commitment(saved(folder,level))
    rd.check(expected(0)==result['0'],'initial parameters')
    n = 0
    for i in range(blocks):
        record = records[i]
        rd.check(record['block']==i,'step order')
        if public is None:
            x,y,stamp = batch(root,g,i)
            rd.check(stamp==record['experience'],'restart episode')
        else:
            a,b,_,_,_ = rd.reconstruct(record['experience'],g,i)
            x,y = torch.tensor(a,dtype=torch.float32),torch.tensor(b,dtype=torch.float32)
        rd.check(record['pre']==grade(w,x,y),('functional pre',i))
        target = y if kind=='live' else y[torch.arange(-1,99)]
        generator = rd.rng(931057,g,i)
        for epoch in range(2):
            order = generator.permutation(100)
            for k in range(5):
                sel = order[20*k:20*k+20]
                n += 1
                loss,norm = update(w,first,second,n,x[sel],target[sel])
                j = 5*epoch+k
                rd.check(loss==record['loss'][j] and norm==record['gradient'][j],
                         ('optimizer',n,loss,record['loss'][j],norm,record['gradient'][j]))
        if i==0 and interrupted:
            w,first,second,n = stop(w,first,second,n)
        size = (i+1)*100
        if size in LEVELS:
            result[str(size)] = commitment(w)
            rd.check(result[str(size)]==expected(size),('parity',i))
    d = dict(group=g,kind=kind,updates=n,reloaded=bool(interrupted),hashes=result)
    if blocks==100:
        d['optimizer'] = rd.digest(b''.join(arr[i].numpy().tobytes() for i in range(6)
                                          for arr in (first,second)))
        if public is None:
            rd.check(d['optimizer']==adam_state(resume(root,kind,g)),'last optimizer')
    return d


def resume(root,kind,g):
    data = torch.load(root/f'{kind}-{g}'/'resume.pt',weights_only=True,map_location='cpu')
    rd.check(data['kind']==kind and data['group']==g,'cache identity')
    return data


def core_replay(root):
    main = resume(root,'live',0)['records']
    control = resume(root,'scramble',0)['records']
    # Both training paths start from independent fresh parameter allocations.
    primary = path(root,'live',0,main)
    uninterrupted = path(root,'live',0,main,interrupted=False)
    rd.check(primary['hashes']==uninterrupted['hashes'],'stopped vs continuous')
    alternative = path(root,'scramble',0,control)
    rd.check(primary['hashes']['0']==alternative['hashes']['0']
             and primary['hashes']['1000']!=alternative['hashes']['1000'],'feedback sensitivity')
    return [primary,uninterrupted,alternative]


def adam_state(data):
    opt = data['opt']
    group, = opt['param_groups']
    rd.check(group['lr']==.002 and group['betas']==(.9,.999) and group['eps']==1.e-8
             and group['weight_decay']==0 and not group['amsgrad'] and not group['maximize']
             and group['params']==list(range(6)), 'Adam configuration')
    rd.check(set(opt['state'])==set(range(6)) and tuple(data['net'])==NAMES,'optimizer slots')
    for i,name in enumerate(NAMES):
        entry = opt['state'][i]
        rd.check(float(entry['step'])==1000 and (entry['exp_avg_sq']>=0).all(),'Adam history')
        for key in ('exp_avg','exp_avg_sq'):
            rd.check(entry[key].shape==data['net'][name].shape and torch.isfinite(entry[key]).all(),
                     'optimizer tensor')
    return rd.digest(b''.join(opt['state'][i][k].numpy().tobytes() for i in range(6)
                              for k in ('exp_avg','exp_avg_sq')))


def review(root,kind,g,record=None):
    folder = root/f'{kind}-{g}'
    data = resume(root,kind,g)
    records = data['records']
    rd.check(len(records)==100 and {c.name for c in folder.glob('*.npz')}==
             {f'{v}.npz' for v in LEVELS},'checkpoint levels')
    initial = commitment(tensors(g))
    weights = {n:saved(folder,n) for n in LEVELS}
    hashed = {str(k):commitment(v) for k,v in weights.items()}
    rd.check(initial==hashed['0'] and commitment([data['net'][k] for k in NAMES])==hashed['10000'],
             'start and final')
    if record is not None:
        rd.check(rd.raw(dict(group=g,kind=kind,records=records,hashes=hashed))==rd.raw(record),
                 'training publication')
    bill = Counter()
    history = []
    markers = {}
    for j,rec in enumerate(records):
        a,b,info = rd.paid(root,g,j)
        history.append(info)
        rd.check(rec['block']==j and rd.raw(rec['experience'])==rd.raw(info),'chronology')
        rd.cost(rec['train'])
        bill['cpu'] += rec['train']['cpu']
        bill['wall'] += rec['train']['wall']
        bill['peak_kib'] = max(bill['peak_kib'],rec['train']['kib'])
        rd.check(len(rec['loss'])==len(rec['gradient'])==10 and
                 all(math.isfinite(q) and q>=0 for q in rec['loss']+rec['gradient']),'metrics')
        bill['clip'] += sum(q>2. for q in rec['gradient'])
        bill['updates'] += len(rec['loss'])
        pre = rec['pre']
        rd.check(0<=pre['hits']<=pre['size']==np.count_nonzero(b)==info['supervised']
                 and pre['ce']>=0 and math.isfinite(pre['ce']) and len(pre['logits'])==64,'pre targets')
        bill['pre_hits'] += pre['hits']
        bill['supervised'] += pre['size']
        if j*100 in LEVELS:
            pred = grade(weights[j*100],torch.from_numpy(a).float(),torch.from_numpy(b).float())
            rd.check(pred==pre,('snapshot predictions',kind,g,j))
            markers[str(j*100)] = dict(hits=pred['hits'],size=pred['size'],ce=pred['ce'])
    return dict(group=g,kind=kind,bill=bill,pre=markers,hashes=hashed,
                optimizer=adam_state(data),history=rd.digest(rd.raw(history)),
                records=rd.digest(rd.raw(records)))


def verify_all(root,folder):
    out = {}
    for kind in rd.LABELS:
        records = rd.records(folder,kind)
        out[kind] = [review(root,kind,g,row) for g,row in enumerate(records)]
    rd.check(all(a['history']==b['history'] and a['hashes']['0']==b['hashes']['0']
                 and a['hashes']['10000']!=b['hashes']['10000'] for a,b in zip(*out.values())),
             'paired comparison')
    return out


def public_restart():
    first,control = (rd.records(Path('survey'),k)[0] for k in rd.LABELS)
    return [path(rd.ROOT,d['kind'],0,d['records'],interrupted=stop_at_one,public=d)
            for d,stop_at_one in ((first,True),(first,False),(control,True))]


def full(root,public):
    row = rd.records(Path('survey'),'live')[0]
    return path(root,'live',0,row['records'],blocks=100,public=row if public else None)


if __name__=='__main__':
    mode = sys.argv[1]
    root = Path(sys.argv[2]) if len(sys.argv)>2 else rd.ROOT
    if mode=='public-restart':
        output = public_restart()
    elif mode=='restart':
        output = core_replay(root)
    elif mode in ('full','public-full'):
        output = full(root,mode=='public-full')
    else:
        rd.check(mode=='records','reader choice')
        output = verify_all(root,Path('survey'))
    print(rd.raw(output).decode())
