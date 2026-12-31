"""Read a locked monitor proposer using per-report statistics and explicit GRU algebra."""
from pathlib import Path
from functools import lru_cache
from math import sqrt
import gzip
import json
import numpy as np
import torch
from torch.nn import functional as F

from gauge.review import gauge_source as src

ROOT = Path('work/.cache/gauge/prior')
SNAP = dict(init=('live',0),hundred=('live',100),thousand=('live',1000),
            live=('live',10000),shift=('shift',10000),repeat=('repeat',10000))
CHANGES = ('history','format','interaction','sham','restore')
check = src.check


@lru_cache(3)
def records(history):
    path = src.FOLDER/('training-'+history+'.json.gz')
    records = json.loads(gzip.decompress(path.read_bytes()))
    check([(r['group'],r['arm']) for r in records]==[(i,history) for i in range(8)],'histories')
    return records


def fingerprint(g,name):
    history,n = SNAP[name]
    record = records(history)[g]
    h = record['hashes'][str(n)]
    if n:
        check(record['records'][n//100-1]['weight']==h,'progress history')
    else:
        check(all(records(k)[g]['hashes']['0']==h for k in ('repeat','shift')),'initialization')
    return h


def load(root,g,name):
    history,n = SNAP[name]
    folder = root/f'{history}-{g}'
    h = fingerprint(g,name)
    with np.load(folder/f'{n}.npz',allow_pickle=False) as archive:
        arrays = {k:archive[k] for k in archive.files}
    layout = {}
    for block,dim in [('embed',(48,23)),('query',(48,48)),('key',(48,48)),
                      ('message',(48,48)),('out',(3,48))]:
        layout[block+'.weight'] = dim
        layout[block+'.bias'] = dim[:1]
    for tag,width in (('ih',96),('hh',48)):
        layout['mix.weight_'+tag] = (144,width)
        layout['mix.bias_'+tag] = (144,)
    check({k:v.shape for k,v in arrays.items()}==layout and all(
        p.dtype==np.float32 and np.isfinite(p).all() for p in arrays.values()),'tensor layout')
    check(src.sha(b''.join(k.encode()+arrays[k].tobytes() for k in sorted(arrays)))==h==
          (folder/f'{n}.sha').read_text(),'frozen prior')
    return {k:torch.from_numpy(p) for k,p in arrays.items()},h


def features(x,y):
    check(len(x)==len(y) and len(x)>=2 and x[:2]==src.OPEN,'prefix')
    up = sum(y[1])-sum(y[0])
    orientation = 1 if up>0 else -1
    integer = np.zeros((18,20),np.int64)
    count = np.zeros(18,np.int64)
    for w,bits in zip(x,y,strict=True):
        src.legal(w)
        check(len(bits)==8 and all(type(v) is int and v in (0,1) for v in bits),'display')
        signed = [0,0]+[orientation*(2*q-1) for q in bits]+[0,0]
        for i,t in enumerate(w):
            j = t//2
            s = 1 if t&1 else -1
            prev2,prev,v,after,next2 = signed[i:i+5]
            same = int(i>0 and t//4==w[i-1]//4)
            direction = same*(1 if i and t%2==w[i-1]%2 else -1)
            last_format = (w[i-1]//2)%2 if i else 0
            vector = (s*v,v,s,s*v*prev,s*v*after,s*prev,s*after,v*prev,v*after,
                      s*prev2,s*next2,prev*after,s*v*prev2,v*prev2,s*v*next2,same,
                      direction,direction*v*s,direction*v*prev,last_format*s*v)
            integer[j] += vector
            count[j] += 1
    check(count.sum()==len(x)*8,'number of reports')
    n = torch.from_numpy(count[:,None]).float()
    flags = torch.tensor([[j%2,int(j>=16)] for j in range(18)],dtype=torch.float32)
    data = torch.cat([torch.from_numpy(integer).float()/torch.sqrt(n+1),torch.log1p(n),flags],1)
    return data.reshape(1,9,2,23),up,count


def network(p,x):
    def project(kind,u,suffix=''):
        return F.linear(u,p[kind+'.weight'+suffix],p[kind+'.bias'+suffix])
    h = F.silu(project('embed',x)).reshape(18,48)
    partner = torch.arange(18)^1
    for _ in range(2):
        queries = project('query',h)
        keys = project('key',h)
        weights = torch.softmax((queries@keys.T)/sqrt(48),dim=-1)
        messages = weights@project('message',h)
        proposals = torch.cat((h[partner],messages),dim=1)
        ir,iu,ic = project('mix',proposals,'_ih').chunk(3,dim=-1)
        hr,hu,hc = project('mix',h,'_hh').chunk(3,dim=-1)
        # Maintain the non-contiguous 48-column slices for CPU activation rounding.
        reset = hr.add_(ir).sigmoid_()
        update = hu.add_(iu).sigmoid_()
        candidate = hc.mul_(reset).add_(ic).tanh_()
        h = candidate+update*(h-candidate)
    return torch.tanh(project('out',h)/2)*32


def controls(coefficients,name):
    z = np.array(coefficients,copy=True)
    scale = 1
    if name=='history':
        z[:,1:] = 0
    elif name=='format':
        z[1::2] = z[::2]
    elif name=='interaction':
        z[:,2] = 0
    elif name=='sham':
        z[:,0] *= -1
        scale = -1
    else:
        check(name=='restore','change type')
    return z,scale


def nearest(values):
    return np.copysign(np.floor(np.abs(values)+np.float32(.5)),values).astype(np.int64)


def scalar_simulator(weights,x):
    # Reconstruct the rounded sequential neural result prior to compilation.
    p = torch.tensor(weights,dtype=torch.float32)
    z = torch.zeros(len(x))
    result = []
    for t in np.asarray(x).T:
        sign = torch.tensor(2*(t%2)-1,dtype=torch.float32)
        a,b,c = p[t//2].T
        state = (a*sign*32+(b+c*sign)*z)/512
        new = 32*torch.tanh(state)
        z = torch.where(new<0,-torch.floor(.5-new),torch.floor(.5+new))
        result.append(z.numpy())
    return np.array(result,dtype=np.int8).T


def infer(params,data,x):
    p,h = params
    values = network(p,data).numpy()
    coefficients = nearest(values)
    train = scalar_simulator(coefficients,x)
    log = dict(parameters=h,features=src.sha(data.numpy().tobytes()),
               unrounded=src.sha(values.tobytes()),active=np.count_nonzero(coefficients,axis=0).tolist(),
               forecast=src.sha(train.tobytes()))
    return log,coefficients,values
