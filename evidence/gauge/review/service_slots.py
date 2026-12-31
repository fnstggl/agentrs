"""Independent CPU replay of local features, partial reuse and the two exchanges."""
from collections import Counter
from math import sqrt
import numpy as np
import torch
from torch.nn import functional as F
from gauge.review import gauge_source as a, induct_state as state

check = a.check
SLOTS = ('retained','erased','memo')


def advance(words,bits,total):
    """Accumulate only newly observed rows. The first two fix the sign."""
    j = int(total[:,20].sum())//8
    check(0<=j<len(words) and len(words)==len(bits) and words[:2]==a.OPEN,'prefix extension')
    x = np.asarray(words[j:])
    ids = x//2
    u = np.where(x&1,1,-1)
    sign = 1 if sum(bits[1])>sum(bits[0]) else -1
    y = np.pad((2*np.asarray(bits[j:])-1)*sign,((0,0),(2,2)))
    l2,l,m,h,h2 = (y[:,i:i+8] for i in range(5))
    prev = np.roll(x,1,axis=1)
    neighbor = (x//4==prev//4).astype(np.int64)
    neighbor[:,0] = 0
    align = np.where((x^prev)&1,-1,1)*neighbor
    fmt = (prev//2)%2
    fmt[:,0] = 0
    columns = np.stack((m*u,m,u,u*m*l,u*m*h,u*l,u*h,m*l,m*h,u*l2,
        u*h2,l*h,u*m*l2,m*l2,u*h2*m,neighbor,align,align*m*u,align*m*l,
        fmt*u*m,np.ones_like(m)),axis=-1)
    np.add.at(total,ids.ravel(),columns.reshape(-1,21))
    check(total[:,20].sum()==8*len(words),'slot counts')
    x = torch.tensor(total,dtype=torch.float32)
    n = x[:,20:21]
    bits = torch.tensor([(i%2,int(i>=16)) for i in range(18)],dtype=torch.float32)
    return torch.cat([x[:,:20]/torch.sqrt(n+1),torch.log1p(n),bits],dim=1)


def project(params,x):
    def affine(layer,v):
        return F.linear(v,params[layer+'.weight'],params[layer+'.bias'])
    h = F.silu(affine('embed',x))
    return torch.stack([h]+[affine(op,h) for op in ('query','key','message')],dim=1)


def finish(params,blocks):
    def affine(layer,v,tag=''):
        return F.linear(v,params[layer+'.weight'+tag],params[layer+'.bias'+tag])
    h,q,k,u = blocks.unbind(dim=1)
    for i in range(2):
        if i:
            q,k,u = (affine(op,h) for op in ('query','key','message'))
        msg = torch.softmax(q@k.T/sqrt(48),dim=1)@u
        inp = torch.cat([h[torch.arange(18)^1],msg],dim=1)
        # Match the CPU recurrent cell's in-place gate arithmetic on strided slices.
        a1,b1,c1 = affine('mix',inp,'_ih').chunk(3,dim=1)
        a2,b2,c2 = affine('mix',h,'_hh').chunk(3,dim=1)
        a2.add_(a1).sigmoid_()
        b2.add_(b1).sigmoid_()
        c2.mul_(a2).add_(c1).tanh_()
        h = c2+b2*(h-c2)
    return 32*torch.tanh(affine('out',h)/2)


def charge_storage(method,keys,old=0,key_size=0,raw_size=0):
    # CPython marshal v4 lengths for runtime object shapes. No serialized
    # input is loaded. Each dict has two delimiter bytes.
    if method=='fresh':
        return 0
    if method=='whole':
        # A later output uses references for its 18 shared field names.
        names = ('bytes','continuous','delivery','edit','features','head','nominated',
                 'prefix','program','scores','skipped','cells','nodes','output','raw',
                 'sha','units','weights')
        names_len = 5*len(names) if old else sum(2+len(k) for k in names)
        graph = 2+4*5+(5+raw_size)+66+(5+18*(5+3*5))
        payload = 2+names_len+graph+4*5+4*66+(5+2*9)+(5+54*9)
        return (old or 2)+5+key_size+payload
    running = 2+(3+5)+(5+5+18*21*4)
    if method in ('incremental','erased'):
        return running
    check(method in ('memo','retained'),'storage type')
    address = 1 if method=='memo' else 5
    return running+7+2+len(keys)*(2+address+5+23*4+5+4*48*4)


class Replay:
    def __init__(self,method,params):
        self.method,self.params = method,params
        self.arr = np.zeros((18,21),np.int64)
        self.history = set()
        self.cache = {}
        self.bytes = 0

    def step(self,words,bits,out,counts):
        m = self.method
        data = advance(words,bits,self.arr)
        check(a.sha(data.numpy().tobytes())==out['features'],'summed features')
        key = a.canonical([words,bits])
        check(a.sha(key)==out['prefix'],'prefix')
        check(key not in self.history,'full memo reuse')
        self.history.add(key)
        slots = [(None if m=='memo' else i,v.tobytes()) for i,v in enumerate(data.numpy())]
        if m in SLOTS:
            new = {}
            for i,feature in enumerate(slots):
                if feature not in self.cache:
                    new.setdefault(feature,i)
            reused = sum(k in self.cache for k in slots)
            saved = 18-len(new)
            active = sum(int(k in self.cache and self.arr[i,20]>0) for i,k in enumerate(slots))
            counts.update(previous=reused,observed_previous=active,same_request=saved-reused,skipped=saved,
                          requests_with_previous=int(reused>0),projected=len(new))
            if self.params is not None:
                batch = project(self.params,data[list(new.values())])
                self.cache.update(zip(new,batch,strict=True))
                pred = finish(self.params,torch.stack([self.cache[k] for k in slots]))
            else:
                self.cache.update(dict.fromkeys(new))
            if m=='erased':
                self.cache.clear()
            elif m=='retained':
                self.cache = {k:self.cache[k] for k in slots}
        else:
            saved = 0
            if self.params is not None:
                pred = state.network(self.params,data.view(1,9,2,23))
        check(saved==out['skipped'],'saved projections')
        self.bytes = charge_storage(m,self.cache,self.bytes,len(key),len(out['program']['raw']))
        check(self.bytes==out['storage'],('storage',m,self.bytes,out['storage']))
        values = np.asarray(out['continuous'])
        check(values.shape==(54,) and np.isfinite(values).all() and np.abs(values).max()<=32
              and np.array_equal(values,values.astype(np.float32)),'continuous')
        if self.params is not None:
            check(np.array_equal(pred.numpy().ravel(),values),
                  ('model',m,len(words),float(np.max(np.abs(pred.numpy().ravel()-values)))))
        return state.nearest(values.astype(np.float32).reshape(18,3))
