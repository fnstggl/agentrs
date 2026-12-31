"""Small, separate synthetic comparison. No installation data or simulator imports."""
import ctypes as C
import json
import os
import resource
import time
import numpy as np

if __package__:
    from . import alt
else:
    import alt


def raw(spec, table):
    """Independent uncompressed board calculation."""
    m,rows,older=spec
    cards=np.array(rows if m>1 else ([rows[0] if m else list(range(5))]*8))
    u=np.zeros((len(table),5),int)
    v=u.copy()
    out=[]
    for x in table.T:
        chips=cards[x//1024]
        lit=(x[:,None]>>(5+chips[:,:5]))&1
        if m>1:
            a=chips[:,5:]
            h=(u+v[:,older]+1)//2 if m==3 else u
            v,u=u,((4-a)*h+8*a*lit+2)//4
        else:
            u=8*lit
        out.append((u*((x[:,None]>>np.arange(5))&1)).sum(1))
    return np.stack(out,axis=1)


def synthetic(i):
    gen=np.random.default_rng([0x4d4958,0x464954,i])
    perm=[gen.permutation(5).tolist() for p in range(8)]
    speed=gen.integers(1,4,size=(8,5)).tolist()
    links=[int(gen.choice([r for r in range(5) if r!=j])) for j in range(5)]
    g=gen.uniform(.85,1.15)*gen.choice([-1,1])
    b=gen.uniform(-2,2)
    x=gen.integers(8192,size=(32,6))
    x[:2]=[[31]*6,[31]*5+[1023]]
    noise=gen.normal(0,.8,x.shape)
    fresh=[gen.integers(8192,size=(64,n)) for n in (12,16)]
    rows=[p+a for p,a in zip(perm,speed)]
    return x,g,b,noise,fresh,rows,links


def objective(spec,x,y):
    # Evaluate the constrained least squares independently on all box faces.
    z=raw(spec,x).ravel()
    a=y.ravel()*(1 if y[1,5]>y.ravel()[:11].mean() else -1)
    slope,intercept=np.linalg.lstsq(np.stack([z,np.ones(len(z))],1),a,rcond=None)[0]
    points=[]
    if .85<=slope<=1.15 and -2<=intercept<=2:
        points.append((slope,intercept))
    for c in (-2.,2.):
        points.append((np.clip(z@(a-c)/(z@z),.85,1.15),c))
    for k in (.85,1.15):
        points.append((k,np.clip((a-k*z).mean(),-2.,2.)))
    return min(float(np.square(k*z+c-a).sum()) for k,c in points)


def quality(spec,x,y,fresh,truth):
    z=raw(spec,x).astype(float)
    inv=(z-z.mean())
    den=(inv*inv).sum()
    slope=(inv*y).sum()/den if den else 0
    intercept=y.mean()-slope*z.mean()
    return float(np.concatenate([np.maximum(0,1-np.abs(t-intercept-slope*raw(spec,w))/8).ravel()
                                  for w,t in zip(fresh,truth)]).mean())


def conventional(x,y):
    lib=C.CDLL(os.environ.get('AFTERGLOW_POOL_LIB','work/.cache/afterglow/pool.so'))
    lib.pool.argtypes=[C.c_int]+[C.c_void_p]*2+[C.c_int]*4+[C.c_void_p]*2
    lib.pool.restype=C.c_int
    x=np.ascontiguousarray(x,np.int32)
    y=np.ascontiguousarray(y,np.float64)
    a=np.empty((29,86),np.int32)
    logs=np.empty((29,5),np.float64)
    n=lib.pool(len(x),x.ctypes.data,y.ctypes.data,862491,14,5200,0,a.ctypes.data,logs.ctypes.data)
    assert n in (1,29)
    a=a[:n]
    a[a[:,0]==2,81:]=0
    if a[0,1:6].tolist()==list(range(5)):
        a[0]=0
    ids=np.unique(a,axis=0,return_index=True)[1]
    price=logs[:n,0]+4.*(a[:,0]==3)-42.*(a[:,0]<=1)
    j=ids[price[ids].argmin()]
    return alt.unpack(a[j]),int(logs[:n,2].sum()),int(logs[:n,4].sum())


def exercise(groups=6):
    start=time.process_time()
    rows=[]
    for i in range(groups):
        words,gain,bias,noise,fresh,board,links=synthetic(i)
        for m in (2,3):
            s=[m,board,links if m==3 else []]
            labels=gain*raw(s,words)+bias+noise
            truth=[gain*raw(s,w)+bias for w in fresh]
            for cap in (16,32):
                x,y=words[:cap],labels[:cap]
                t=time.process_time()
                fit,log=alt.solve(x.tolist(),y.tolist())
                cpu=time.process_time()-t
                t=time.process_time()
                other,ev,orders=conventional(x,y)
                pool=time.process_time()-t
                choices=[log['minimum'],log['medoid'],fit]
                for q,c in zip(choices,log['losses']):
                    assert abs(objective(q,x,y)-c)<1.e-6
                score={name:quality(k,x,y,fresh,truth) for name,k in zip(
                    ('pool_minimum','alt_minimum','alt_medoid','alt'),[other]+choices)}
                rows.append(dict(i=i,law=m,n=cap,score=score,seconds=cpu,pool_seconds=pool,
                                 evaluations=log['evaluations'],orders=log['orders'],ticks=log['context_ticks'],
                                 pool_evaluations=ev,pool_orders=orders,mode=fit[0]))
    aggregate={}
    for m in (2,3):
        for n in (16,32):
            data=[r for r in rows if r['law']==m and r['n']==n]
            aggregate[f'{m}/{n}']={k:sum(r['score'][k] for r in data)/groups for k in rows[0]['score']}
    return dict(groups=groups,aggregate=aggregate,pairs=rows,
                max_cpu=max(r['seconds'] for r in rows),
                total_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    print(json.dumps(exercise(),indent=1,sort_keys=True))
