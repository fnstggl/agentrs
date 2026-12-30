"""Independent practice-tape reader for the measurement-value study."""
import base64
import ctypes as ct
from functools import lru_cache
import hashlib
import io
import json
import lzma
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

import numpy as np


@lru_cache(1)
def native():
    source = Path(__file__).with_name('uniform_question.cpp')
    with TemporaryDirectory() as directory:
        path = Path(directory)/'summary.so'
        run(['c++','-std=c++17','-O3','-fPIC','-shared',source,'-o',path],check=True)
        fn = ct.CDLL(str(path)).summarize
    fn.argtypes = [ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def summary(q,y):
    n,cols = q.shape
    assert y.shape==(n,16) and q.dtype==y.dtype==np.int16
    q,y = map(np.ascontiguousarray,(q,y))
    out = np.empty((2,cols,7))
    numerator = np.empty((2,cols),np.int32)
    status = native()(n,cols,q.ctypes.data,y.ctypes.data,out.ctypes.data,numerator.ctypes.data)
    assert status==0
    return out,numerator


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a if type(a) is bytes else np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@lru_cache(1)
def support():
    # Initial height varies fastest. Preserve every clipped preimage.
    code = np.unravel_index(np.arange(12*3**7), (3,)*7+(12,))[::-1]
    positions = np.asarray(code)
    for j in range(1,8):
        positions[j] = (positions[j-1]+positions[j]-1).clip(0,11)
    index = np.arange(96)
    fields = np.zeros((97,len(code[0])),dtype=bool)
    fields[:96] = abs(positions[index//12]-(index%12)[:,None])<=1
    return fields


def alias(words):
    column,y = divmod(np.asarray(words),12)
    return 12*(column//2)+y


def measure(field,mode,words):
    fired = field[alias(words)]
    # Rows are words, pulse offsets, then hypotheses.
    starts = fired.copy()
    starts[:,1:,:] &= ~(fired[:,:-1,:] & mode.astype(bool))
    return starts.sum(1,dtype=np.int16).T


def conditioned(w,y):
    bits = support()[alias(w)]
    raw = bits.sum(1,dtype=np.int16)
    runs = bits[0:,:1].sum(1,dtype=np.int16)
    runs += (bits[:,1:] & ~bits[:,:-1]).sum(1,dtype=np.int16)
    a,b = [np.flatnonzero((v==y[:,None]).all(0)) for v in (raw,runs)]
    paths = np.concatenate([a,b])
    assert len(paths)>0
    return paths,np.arange(len(paths))>=len(a)


def initial(rng):
    n = int(rng.choice([1,2,2,3,3,4,5]))
    q = rng.integers(192,size=(n,32))
    q[:rng.integers(n+1),1::2] = 192
    pos = [int(rng.integers(12))]
    for step in rng.integers(-1,2,7):
        pos.append(max(0,min(11,pos[-1]+int(step))))
    mode = int(rng.integers(2,size=1)[0])
    replies = []
    for word in q:
        count,last = 0,False
        for t in word:
            hit = t<192 and abs(pos[t//24]-int(t)%12)<=1
            count += int(hit and not (mode and last))
            last = hit
        replies.append(count)
    return q,np.array(replies,np.int16)


def repeat(sites,widths=(1,2,4,8),blank=True):
    x = np.repeat(sites,widths)
    word = np.full(32,192)
    stride = 2 if blank else 1
    word[:stride*len(x):stride] = x
    return word


def describe(field,mode,words,anchor,reference):
    q = measure(field,mode,np.vstack([np.full(32,192),anchor,words]))
    y = measure(field,mode,reference)
    u,integers = summary(q,y)
    return q[:,2:],u,integers


def properties(words,anchor):
    freq = np.zeros((len(words),193),np.int64)
    np.add.at(freq,(np.arange(len(words))[:,None],words),1)
    hist = freq[:,:192]
    left,right = words[:,:-1],words[:,1:]
    valid = (left<192)&(right<192)
    common = np.minimum(hist,np.bincount(anchor,minlength=193)[:192]).sum(1)
    return np.column_stack([(words<192).mean(1),valid.mean(1),((left==right)&valid).mean(1),
              np.count_nonzero(hist,axis=1)/32, (hist==1).sum(1)/32, (hist>=4).sum(1)/8,
              hist.max(1)/32, (hist**2).sum(1)/1024, (hist**3).sum(1)/32768,
              ((left//12==right//12)&valid).mean(1), ((left%12==right%12)&valid).mean(1), common/32])


def feature(words,anchor,q,u,mode):
    p = np.full(len(mode),1./len(mode))
    p /= p.sum()
    columns = [properties(words,anchor)]
    for a in u:
        v = a/np.array([6.,1.,64.,1.,1.,1.,1.])
        columns += [v[2:],np.tile(v[0],(len(words),1))]
    mu = p@q
    spread = np.sqrt((p@np.square(q.astype(float)) - mu**2).clip(0))
    context = np.array([np.log2(1/(p@p))/8,p.max(),p@mode])
    columns += [mu/32,spread/16,np.tile(context,(len(words),1))]
    return np.column_stack(columns).astype(np.float32)


def design(rng,field,mode):
    anchor = repeat(rng.integers(192,size=4))
    words = list(rng.integers(192,size=(8,32)))
    words.extend(repeat(x) for x in rng.integers(192,size=(8,4)))
    words.extend(repeat(x,rng.permutation([1,2,4,8,16]),False)
                 for x in rng.integers(192,size=(8,5)))
    words.extend(repeat(x,[1,1,2,2,4,4,8,10],False)
                 for x in rng.integers(192,size=(8,8)))
    ref = rng.integers(192,size=(16,48))
    _,u,credit = describe(field,mode,words,anchor,ref)
    elite = []
    statistics = [u[0,2:,0],u[0,2:,6]-u[0,0,6],u[1,2:,6]-u[1,0,6]]
    for k in (1,2):
        for val in statistics:
            elite.append(int(np.argsort(val,kind='stable')[-k]))
    p = field[alias(np.arange(192))].mean(1)
    weight = p*(1-p)+1.e-4
    substitutions = rng.choice(192,size=16,p=weight/weight.sum())
    for i,t in enumerate(substitutions):
        w = words[elite[i%6]].copy()
        offset = int(rng.integers(32))
        if rng.integers(2):
            w[w==w[offset]] = t
        else:
            w[offset:offset+int(rng.integers(1,9))] = t
        words.append(w)
    words = np.asarray(words)
    q,u,_ = describe(field,mode,words,anchor,ref)
    x = feature(words,anchor,q,u,mode)
    return anchor,words,ref,q,x


def sample(h,j,details=False):
    rng = np.random.default_rng([741183,h,j])
    w,y = initial(rng)
    ids,modes = conditioned(w,y)
    def draw(n):
        pick = rng.integers(len(ids),size=n)
        return support()[:,ids[pick]],modes[pick]
    n = int(rng.choice([16,32,64,96]))
    field,mode = draw(n)
    assert (measure(field,mode,w)==y).all()
    anchor,words,ref,q,x = design(rng,field,mode)
    copies,sensor = draw(128)
    goals = rng.integers(192,size=(16,48))
    assert (measure(copies,sensor,w)==y).all()
    a = measure(copies,sensor,np.vstack([np.full(32,192),anchor,words]))
    b = measure(copies,sensor,goals)
    _,numerator = summary(a,b)
    gain = ((numerator[:,2:]-numerator[:,:1]).T/(128*16)).astype(np.float32)
    r = int(rng.integers(1,48))
    wrong = np.concatenate((gain[-r:],gain[:-r]))
    info = dict(opening=digest(w,y),design=digest(words,anchor,ref,q),feedback=digest(goals,a,b),
                n=len(w),compatible=len(ids),bank=n,prior=2*len(support().T)*len(w),
                predictions=n*(34+50+2*len(ref)),queries=129*len(w)+128*(len(a.T)+len(b.T)),
                pulses=32*(129*len(w)+128*len(a.T))+48*128*len(b.T))
    row = np.column_stack((x,gain,wrong))
    if details:
        return row,info,(a,b,ref,goals,r,words,anchor,field,mode)
    return row,info


def records(root,h):
    raw = (root/f'lessons-{h}.xz.b64').read_bytes().strip()
    notes,models = json.loads(lzma.decompress(base64.b64decode(raw,validate=True)))
    assert len(notes)==10 and len(models)==2
    assert all((v['h'],v['b'])==(h,b) for b,v in enumerate(notes))
    assert [(v['h'],v['start'],v['stop']) for v in models]==[(h,0,100),(h,100,1000)]
    return notes,models


def block(h,b,note,totals):
    rows = []
    assert len(note['lessons'])==100
    for j,expected in enumerate(note['lessons'],100*b):
        row,info,detail = sample(h,j,True)
        obs,answers,ref,goals,r,*_ = detail
        if info!=expected:
            raise ValueError((h,j,[k for k in info if info[k]!=expected[k]]))
        assert np.all(obs[:,0]==0) and 0<r<48
        assert np.array_equal(row[:,-2:],np.roll(row[:,-4:-2],r,axis=0))
        totals['overlap'] += int(np.any(np.all(ref[:,None,:]==goals[None,:,:],axis=2)))
        totals['negative'] += (row[:,-4:-2]<0).sum(axis=0)
        totals['unique_feedback'] += int(info['compatible']==1)
        totals['predictions'] += info['predictions']
        totals['prior'] += info['prior']
        rows.append(row)
    for key in ('queries','pulses'):
        cost = sum(v[key] for v in note['lessons'])
        assert cost==note[key]
        totals[key] += cost
    array = np.ascontiguousarray(rows)
    assert array.shape==(100,48,49) and array.dtype==np.float32 and np.isfinite(array).all()
    stream = io.BytesIO()
    np.save(stream,array,allow_pickle=False)
    assert note['state']==digest(stream.getvalue()) and note['bytes']==len(stream.getvalue()), (h,b)
    return array


def identity(model):
    h = hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        a = t.detach().numpy()
        h.update(json.dumps([name,a.dtype.str,list(a.shape)],separators=(',',':')).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def initialize(h):
    import torch
    from torch import nn
    torch.manual_seed(7251497+h)
    model = nn.Module()
    model.net = nn.Sequential(nn.Linear(45,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    return model,torch.optim.AdamW(model.parameters(),lr=.004)


def optimize(models,array,h,b):
    import torch
    rng = np.random.default_rng([701499,h,b])
    tensor = torch.from_numpy(array)
    for _ in range(8):
        for ids in np.split(rng.permutation(100),5):
            items = tensor[ids]
            record = []
            for arm,(model,optimizer) in enumerate(models):
                features = items[:,:,:45]
                if arm==2:
                    features = features.clone()
                    features[:,:,12:] = 0
                returns = items[:,:,47:] if arm==1 else items[:,:,45:47]
                optimizer.zero_grad(set_to_none=True)
                residual = model.net(features)/5-returns
                level = residual.square().mean()
                centered = residual-residual.mean(dim=1,keepdim=True)
                loss = 25 * (level + 2*centered.square().mean())
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if arm==2:
                    assert torch.count_nonzero(model.net[0].weight.grad[:,12:]).item()==0
                record.append([loss.item(),norm.item()])
                optimizer.step()
            yield record


def history(root,h):
    import torch
    notes,checkpoints = records(root,h)
    models = [initialize(h) for _ in range(3)]
    begin = [identity(m) for m,o in models]
    assert len(set(begin))==1
    totals = dict(h=h,queries=0,pulses=0,predictions=0,prior=0,overlap=0,unique_feedback=0,
                  negative=np.zeros(2,dtype=np.int64),clipped=np.zeros(3,dtype=np.int64))
    for check in checkpoints:
        assert begin==check['initial'] and check['parameters']==7234
        first,last = check['start']//100,check['stop']//100
        assert [v['state'] for v in notes[first:last]]==check['blocks']
        log = []
        for b in range(first,last):
            array = block(h,b,notes[b],totals)
            log.extend(optimize(models,array,h,b))
        for j,(replay,reference) in enumerate(zip(log,check['log'],strict=True)):
            assert replay==reference,(h,first,j,replay,reference)
        totals['clipped'] += (np.array(log)[:,:,1]>1).sum(0)
        begin = [identity(m) for m,o in models]
        assert begin==check['digests']
        stream = io.BytesIO()
        torch.save([(m.state_dict(),o.state_dict()) for m,o in models],stream)
        assert len(stream.getvalue())==check['bytes'] and digest(stream.getvalue())==check['state']
    for key in ('negative','clipped'):
        totals[key] = totals[key].tolist()
    return dict(totals,lessons=1000,updates_per_arm=400,matched=True)


if __name__=='__main__':
    from time import process_time
    import torch
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).resolve().parent
    if root.name=='review':
        root=root.parent
    root = Path(sys.argv[1]) if len(sys.argv)>1 else root
    for h in (map(int,sys.argv[2:]) if len(sys.argv)>2 else range(8)):
        tick = process_time()
        result = history(root,h)
        print(json.dumps(result,sort_keys=True,separators=(',',':')),flush=True)
        print(h,round(process_time()-tick,2),file=sys.stderr,flush=True)
