"""Estimate binding preferences from the paid prefix and release a single graph per arm."""
import ctypes as ct
from functools import lru_cache
import gzip
from io import BytesIO
import json
import sys
import numpy as np
from .features import query
from .port import history
from .records import HERE,FIRST,CACHE,read,archive,path,canonical,measure,digest,require
from .solve import emit

MODES = ('real','flat','scrambled','zero','initial','random','fresh')
PAIR = np.triu_indices(24,1)


def recover(h,m,e):
    data = (CACHE/'frozen'/str(h)/f'{m}{e}.npz').read_bytes()
    info = json.loads(gzip.decompress(path('prior').read_bytes()))
    row, = [v for v in info if (v['h'],v['mode'],v['epoch'])==(h,m,e)]
    require(row['file']==digest(data),'frozen file')
    with np.load(BytesIO(data),allow_pickle=False) as saved:
        weights = dict(saved)
    require(digest(b''.join(k.encode()+v.tobytes() for k,v in weights.items()))==row['sha'],'weights')
    return weights,row['sha']


def predict(values,weights,depth):
    def linear(tag,input):
        return input@weights[tag+'.weight'].T+weights[tag+'.bias']
    n = len(values)
    clear = (1-np.eye(n,dtype=np.float32))[:,:,None]
    z = np.tanh(linear('emb',values))*clear
    for _ in range(depth):
        by_channel = z.transpose(2,0,1)
        product = (by_channel@by_channel).transpose(1,2,0)/(n-2)**.5
        marg = z.mean(1)
        signal = np.concatenate([z,marg[:,None]+marg[None,:],product],-1)
        z = (z+np.tanh(linear('update',signal)))*clear
    return linear('pred',z)[...,0]


def forecast(h,m,x,y):
    # h selects an independent training history. It is never a network input.
    mode = {'fresh':'real','flat':'real','initial':'real','zero':'local'}.get(m,m)
    if m=='random':
        rng = np.random.default_rng(772052)
        z = np.zeros((24,24))
        z[PAIR] = rng.normal(size=len(PAIR[0]))
        z += z.T
        prior = 'noise'
    else:
        params,prior = recover(h,mode,0 if m=='initial' else 12)
        z = predict(query(x,y),params,0 if mode=='local' else 2).astype(np.float64)
        z = (z+z.T)*.5
    guide = np.clip(z-z[PAIR].mean(),-2.5,2.5)
    np.fill_diagonal(guide,0)
    require(np.isfinite(z).all(),'logits')
    return guide,dict(prior=prior,logits=digest(z.tobytes()),guide=digest(guide.tobytes()),
                      minimum=float(z[PAIR].min()),maximum=float(z[PAIR].max()),
                      spread=float(guide[PAIR].std()))


@lru_cache(1)
def native():
    fn = ct.CDLL(str(HERE/'.cache'/'reserve_guided.so')).guide
    fn.argtypes = [ct.c_int]+[ct.c_void_p]*3+[ct.c_double]+[ct.c_int]*4+[ct.c_void_p,ct.c_int]
    fn.restype = ct.c_int
    return fn


def search(x,y,guide,params):
    n = len(x)
    x,y = (np.ascontiguousarray(t,dtype=np.int32) for t in (x,y))
    scores = np.ascontiguousarray(guide,dtype=np.float64)
    require(x.shape==y.shape==(n,14) and scores.shape==(24,24),'search inputs')
    output = ct.create_string_buffer(65536)
    err = native()(n,x.ctypes.data,y.ctypes.data,scores.ctypes.data,*params,output,len(output))
    require(err==0,'search '+str(err)+' '+output.value.decode()[:120])
    return json.loads(output.value)


def proposal(x,y,h,m):
    history(x,y,len(x))
    guide,meta = forecast(h,m,x,y)
    params = (.9,1,44,80,6) if m=='fresh' else (.0 if m=='flat' else .45,0,20,64,5)
    out = search(x,y,guide,params)
    w = out.pop('work')
    require(w['search']['coordinates']==w['moves'],'moves')
    require(w['search']['mutations']==w['trials']-w['invalid'],'rejected')
    require(m!='flat' or w['different']==0,'disabled')
    w.update(meta,settings=params,prefix=digest(canonical([x,y])))
    return out,w


def lower(choice,cost,edit='intact'):
    row,fee = measure(emit,choice['kind'],choice['jobs'],edit)
    total = dict(cpu=cost['cpu']+fee['cpu'],wall=cost['wall']+fee['wall'],
                 kib=max(cost['kib'],fee['kib']))
    return dict(row,cost=total,fit=cost,emission=fee)


def unit(tape,m):
    x,y = tape['x'],tape['y']
    require(tape['sha']==digest(canonical([x,y])) and m in MODES,'source')
    h = tape['g']-FIRST
    arms,log = {},{}
    for n,suffix in [(16,''),(32,'-cold')]:
        (out,work),cost = measure(proposal,x[:n],y[:n],h,m)
        arms[m+suffix] = lower(out['chosen'],cost)
        if m in ('flat','real'):
            arms[m+'-rank'+suffix] = lower(out['ranked'],cost)
        log[n] = work
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],arms=arms,log=log)


if __name__=='__main__':
    b = sys.argv[1]
    data = read('tapes-'+b)
    for mode in sys.argv[2:] or MODES:
        require(mode in MODES,'incompatible stage')
        archive(mode+'-'+b,lambda g,k:unit(data[g,k],mode))
        for r in read(mode+'-'+b).values():
            require({mode,mode+'-cold'}<=r.get('arms',{}).keys(),'wrong archive schema')
