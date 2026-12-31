"""Single-law engineering checks at earlier beam widths."""
import ctypes as C,time,os
import numpy as np
lib=C.CDLL(os.environ.get('DESPIKE_RIVAL_LIB','work/.cache/despike/rival.so'))
lib.beam.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_int]+[C.c_void_p]*3
lib.beam.restype=C.c_int

def run(x,y,sign,g,width):
    top=np.zeros((width[-1],16),'i4')
    stats=np.zeros(16,'u8')
    limits=np.array(width,'i4')
    x=np.ascontiguousarray(x,'i4')
    y=np.ascontiguousarray(y,'i4')
    t=time.process_time()
    rows=lib.beam(len(x),x.ctypes.data,y.ctypes.data,sign,g,limits.ctypes.data,top.ctypes.data,stats.ctypes.data)
    return top[:rows],stats.tolist(),time.process_time()-t

def trial(seed,n,g,tape='spread'):
    rng=np.random.default_rng(seed)
    a=rng.permutation(32)[:15].reshape(g,-1)
    sign=int(rng.integers(2))
    x=rng.integers(8,size=(32,35))
    if tape=='spread':
        for i in range(2,32):
            p=rng.permutation(np.repeat(np.arange(8),4))
            x[i]=np.r_[p,p[:3]]
    if tape=='isolate':
        for i in range(2,32):
            p=rng.permutation([0]*13+list(range(1,7))+[7]*13)
            x[i]=np.r_[p,p[:3]]
    x[0]=0
    x[1]=7
    pred=lambda ix: np.sort(np.sort(x[:,np.arange(31,35)[:,None,None,None]-ix],-1)[...,ix.shape[-1]//2],-1)[...,ix.shape[-2]//2]
    yy=pred(a[None])[:,:,0]
    y=7-yy if sign else yy
    y=(y+(rng.random(y.shape)<.05)*rng.integers(1,8,size=y.shape))%8
    widths=[96,192,384] if g==3 else [384,1600,2560,3000,384]
    res,stats,sec=run(x[:n],y[:n],sign,g,widths)
    specs=res[:,1:].reshape(len(res),g,-1)
    val=pred(specs)
    errors=np.sum(val[2:n]!=(7-y if sign else y)[2:n,:,None],axis=(0,1))
    assert np.all(res[:,0]==4*(n-2)-errors)
    same=lambda ix:sorted(sorted(u)for u in ix)
    true=[i for i,v in enumerate(specs)if same(a)==same(v)]
    err=int(np.sum((7-y if sign else y)[2:n]!=yy[2:n]))
    print(tape,seed,g,n,err,int(errors[0]),true if true else '-',round(float(np.mean(val[:,:,0]==yy)),3),round(sec,3),stats[:9] if seed==1100 else '',flush=True)

if __name__=='__main__':
    for scheme,limit in (('spread',8),('isolate',4),('plain',4)):
        for ss in range(1100,1100+limit):
            for arity in (3,5):
                for count in (16,32):
                    trial(ss,count,arity,scheme)
