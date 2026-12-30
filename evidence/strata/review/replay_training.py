"""Recreate practice measurements, conditional statistics and paired updates locally."""
import base64
import hashlib
import io
import json
import lzma
import sys
from pathlib import Path
from functools import lru_cache
from itertools import product
from time import process_time

import numpy as np
import torch

from lab.event_split import EventSplit

STOPS = (32,160,500)


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


def weights_id(model):
    h = hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        x = t.detach().numpy()
        h.update(json.dumps([name,x.dtype.str,list(x.shape)],separators=(',',':')).encode())
        h.update(x.tobytes())
    return h.hexdigest()


@lru_cache(1)
def prior():
    """One equally likely proposal string per row, in lexicographic order."""
    moves = np.array(list(product(range(12), *[(-1,0,1)]*7)),dtype=np.int8)
    for i in range(1,8):
        moves[:,i] = np.clip(moves[:,i-1]+moves[:,i],0,11)
    # Index 96 is the blank. Once per process, construct the public support.
    table = np.zeros((len(moves),97),dtype=bool)
    for t in range(96):
        table[:,t] = abs(moves[:,t//12]-t%12)<=1
    return table


def stimulus(h,j):
    rng = np.random.default_rng([913416,h,j])
    positions = [rng.integers(0,12,32)]
    for _ in range(7):
        positions.append((positions[-1]+rng.integers(-1,2,32)).clip(0,11))
    mode = rng.integers(0,2,32).astype(bool)
    n = (2,4,6,8,4,6,4,8)[j%8]
    initial = rng.integers(0,192,(n,32))
    guarded = rng.integers(n+1)
    initial[:guarded,1::2] = 192
    pairs = rng.integers(0,192,(12,2))
    future = np.full((56,32),192)
    future[:12,0] = future[12:24,0] = pairs[:,0]
    future[:12,2] = future[12:24,1] = pairs[:,1]
    future[24:] = rng.integers(0,192,(32,32))
    all_words = np.vstack([initial,future])
    lane, height = divmod(all_words,12)
    # Column pairs share the same center during practice.
    distance = np.abs(np.array(positions)[np.minimum(lane//2,7)]-height[:,:,None])
    contact = (distance<=1) & (lane[:,:,None]<16)
    active = contact.copy()
    active[:,1:] &= ~(contact[:,:-1] & mode)
    replies = active.sum(axis=1,dtype=np.int64).T.copy()
    return initial, replies[:,:n], future, replies[:,n:]


def sites(words):
    col, height = divmod(words,12)
    return 12*(col//2)+height


def features(words,observed):
    """Use packed six-bit readings as an exact equality index on both modes."""
    table = prior()
    selected = table.T.copy()[sites(words)]
    raw = selected.sum(axis=1,dtype=np.int16)
    runs = (selected[:,1:] & ~selected[:,:-1]).sum(axis=1,dtype=np.int16)
    runs += selected[:,0]
    keys = 1 << (6*np.arange(len(words),dtype=np.int64))
    dose, recovery = keys@raw, keys@runs
    observed_ids = observed@keys
    means = np.zeros((32,96),np.float32)
    links = np.zeros((32,96,96),np.float32)
    totals = np.zeros(32,np.int64)
    for code in np.unique(observed_ids):
        p = table[dose==code,:96]
        q = table[recovery==code,:96]
        count = len(p)+len(q)
        assert count>0
        ids = observed_ids==code
        # All path counts and outer products are exact integers below 2**24.
        means[ids] = (p.sum(axis=0)+q.sum(axis=0))/count
        block = q.astype(np.float32)
        links[ids] = (block.T@block)/count
        totals[ids] = count
    return means,links,totals.tolist()


def batch(h,j):
    w,r,q,y = stimulus(h,j)
    a,b,n = features(w,r)
    x = np.tile(sites(q)[None],(32,1,1))
    info = dict(tape=sha(w.tobytes(),r.tobytes()),future=sha(q.tobytes(),y.tobytes()),
                features=sha(a.tobytes(),b.tobytes()),bank=n,n=len(w),queries=r.size+y.size)
    tensors = tuple(torch.from_numpy(v) for v in (a,b,x,y.astype('f')))
    return tensors,info


def same(a,b):
    if isinstance(a,torch.Tensor):
        return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(v,w) for v,w in zip(a,b))
    return a==b


def archive(root,h):
    encoded = (root / f'compiled-{h}.xz.b64').read_bytes()
    logs, executions = json.loads(lzma.decompress(base64.b64decode(encoded.strip(),validate=True)))
    assert [r['stop'] for r in logs]==list(STOPS)
    commits = dict(initial=logs[0]['initial'][0],early=logs[0]['digests'][0],
                   middle=logs[1]['digests'][0],learned=logs[2]['digests'][0],
                   scramble=logs[2]['digests'][1])
    assert len(executions)==4 and all(e['weights']==commits and e['group']==h for e in executions)
    return {r['stop']:r for r in logs}


def serialized(nets,optim):
    buf = io.BytesIO()
    torch.save([(n.state_dict(),o.state_dict()) for n,o in zip(nets,optim)],buf)
    return buf.getvalue()


def run(h,root):
    records = archive(root,h) if (root/f'compiled-{h}.xz.b64').is_file() else None
    nets,optim = [],[]
    for _ in range(2):
        torch.manual_seed(2371353+h)
        nets.append(EventSplit())
        optim.append(torch.optim.AdamW(nets[-1].parameters(),lr=6e-3))
    assert same(nets[0].state_dict(),nets[1].state_dict())
    start = 0
    results = []
    for stop in STOPS:
        tick = process_time()
        base = root / f'compiler-{h}-{stop}'
        begin = list(map(weights_id,nets))
        log = []
        for j in range(start,stop):
            (a,b,x,y),info = batch(h,j)
            tau = max(0.4,1-j/240)
            values = []
            for m,o,target in zip(nets,optim,(y,torch.cat([y[-1:],y[:-1]]))):
                o.zero_grad(set_to_none=True)
                loss = m.loss(a,b,x,target,tau,j>=80)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(m.parameters(),max_norm=1.,error_if_nonfinite=True)
                values.append([loss.item(),norm.item()])
                o.step()
            info['values'] = values
            log.append(info)
        record = records[stop] if records else json.loads(base.with_suffix('.json').read_text())
        assert (h,start,stop,begin)==(record['h'],record['start'],record['stop'],record['initial'])
        assert record['parameters']==sum(p.numel() for p in nets[0].parameters())==4367
        assert record['episodes']==len(log)*32 and record['queries']==sum(r['queries'] for r in log)
        for j,(replayed,saved) in enumerate(zip(log,record['log'],strict=True),start):
            if replayed!=saved:
                raise ValueError((h,j,[key for key in replayed if replayed[key]!=saved[key]]))
        assert list(map(weights_id,nets))==record['digests']
        if records:
            # Match the saved joint model and optimizer commitment without
            # requiring local weights. Byte identity needs the original runtime.
            data = serialized(nets,optim)
        else:
            data = base.with_suffix('.pt').read_bytes()
        assert len(data)==record['bytes'] and sha(data)==record['state']
        if not records:
            stored = torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
            for m,o,(weights,state) in zip(nets,optim,stored,strict=True):
                assert same(m.state_dict(),weights) and same(o.state_dict(),state)
        results.append(dict(stop=stop,episodes=len(log)*32,queries=record['queries'],
                            agreement=True,clipped=[sum(r['values'][arm][1]>1 for r in log)
                                                    for arm in range(2)]))
        print(h,stop,round(process_time()-tick,3),flush=True,file=sys.stderr)
        start=stop
    return dict(h=h,checks=results)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base = Path(__file__).resolve().parent
    if base.name=='review':
        base = base.parent
    root = Path(sys.argv[1]) if len(sys.argv)>1 else base
    for h in (map(int,sys.argv[2:]) if len(sys.argv)>2 else range(8)):
        print(json.dumps(run(h,root),sort_keys=True,separators=(',',':')),flush=True)
