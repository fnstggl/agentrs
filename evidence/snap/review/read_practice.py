"""Rebuild the practice stream and weighted fits. Only locate() is shared."""
import ctypes as C
import gzip,hashlib,json,os,time
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np

ROOT=Path('snap')
DIM=110
N=100
OPEN=np.array([[0]*4,[1,16,17,0]])
q=np.arange(256,dtype='i4')
DIST=np.square(q[:,None]%16-q%16)+np.square(q[:,None]//16-q//16)
SEED=372453


def sha(v):
    if isinstance(v,np.ndarray):
        v=v.tobytes()
    if not isinstance(v,bytes):
        v=json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    return hashlib.sha256(v).hexdigest()


def design(h,b,n=N):
    rng=np.random.default_rng([45374,h,b])
    kinds=rng.integers(3,size=n)
    words=rng.integers(256,size=(n,32,4))
    words[:,:2]=OPEN
    dx,dy=rng.integers(2,size=(2,n,64))
    cells=np.arange(64)
    grid=cells%8*2+cells//8*32+dx+16*dy
    perm=np.argsort(rng.random((n,64)),axis=1)
    pos=rng.integers(16,size=(n,22,2))
    walks=[pos]
    for step in rng.integers(-3,4,size=(3,n,22,2)):
        walks.append((walks[-1]+step).clip(0,15))
    short=np.stack(walks,axis=2)@np.array([1,16])
    words[:,24:]=short[:,14:]
    for i,j in enumerate(kinds):
        if j==1:
            words[i,2:16]=grid[i,perm[i,:56]].reshape(14,4)
        elif j==2:
            words[i,2:16]=short[i,:14]
    order=np.argsort(rng.random((n,64)),axis=1)
    return words,order,kinds


def apply(loc,colors,credit,divider,x):
    """Select by integer distance and lower site ID. Independent simultaneous paths."""
    n,b,_=x.shape
    i=np.arange(n)[:,None]
    prev=np.zeros((n,b),dtype=int)
    response=[]
    visits=[]
    for t in x.transpose(2,0,1):
        cost=DIST[t[:,:,None],loc[:,None,:]]*256+loc[:,None,:]
        cost[np.arange(n)[:,None],np.arange(b),prev]-=256*credit[:,None]
        prev=np.where(loc[:,None,:]<0,1000000,cost).argmin(2)
        visits.append(prev)
        response.append(np.where(divider[:,None]>0,(t%16>=divider[:,None]),colors[i,prev]))
    return np.stack(response,2).astype('u1'),np.stack(visits,2)


def simulate(h,b,x):
    r=np.random.default_rng([45373,h,b])
    n=len(x)
    reverse=r.integers(2,size=n)
    site=np.full((n,6),-1,int)
    site[:,0]=0
    color=np.zeros_like(site)
    divider=np.zeros(n,int)
    credit=np.zeros(n,int)
    count=Counter()
    for i in range(n):
        if r.integers(5)==0:
            divider[i]=r.integers(4,13)
            count['divider']+=1
            continue
        size=int(r.integers(2,7))
        credit[i]=(0,4,9)[r.integers(3)]
        count[f'handles_{size}']+=1
        count[f'credit_{credit[i]}']+=1
        live=[]
        while len(live)<size-1:
            z=int(r.integers(256))
            if DIST[0,z]>=16 and all(DIST[z,j]>=9 for j in live):
                live.append(z)
        perm=r.permutation(np.arange(1,size)>=(size+1)//2)
        ix=np.argsort(live)
        site[i,1:size]=np.array(live)[ix]
        color[i,1:size]=perm[ix]
    clean,_=apply(site,color,credit,divider,x)
    flips=np.concatenate(r.random((2,n,16,4))<.05,axis=1)
    count['noise_bits']=int(flips.sum())
    result=(clean^reverse[:,None,None]^flips).astype('u1')
    assert not clean[:,:2].any()
    return result,count


@lru_cache(None)
def native():
    z=C.CDLL(os.getenv('SNAP_REPLAY_LIB','work/.cache/snap/locate.so'))
    z.locate.argtypes=[C.c_int]*6+[C.c_void_p]*5
    z.locate.restype=None
    return z


def candidates(x,y):
    n=len(x)
    assert x.shape==y.shape==(n,16,4) and x.min()>=0 and x.max()<256 and y.min()>=0 and y.max()<2
    commands=np.ascontiguousarray(x,dtype='i4')
    labels=np.ascontiguousarray(y,dtype='i4')
    raw=np.zeros((n,13,18),dtype='i4')
    err=np.zeros((n,13),dtype='i4')
    count=np.zeros((n,5),dtype='u8')
    call=native().locate
    for k in range(n):
        call(64,6,96,0,SEED,1,*(v[k].ctypes.data for v in (commands,labels,raw,err,count)))
    assert (count[:,1:4]==[15,1152,0]).all() and (count[:,4]<=12*95).all()
    assert ((raw[:,0,0]>=1)&(raw[:,0,0]<=15)).all() and not raw[:,0,1:].any()
    assert not raw[:,1:,0].any() and (raw[:,1:,1]==[0,16]*6).all()
    u=raw[:,1:,2:10]
    c=raw[:,1:,10:]
    assert not u[:,:,0].any() and (np.diff(u,axis=2)>0).all() and u.max()<256
    assert not c[:,:,0].any() and (c.sum(2)==4).all() and c.min()>=0 and c.max()<=1
    assert (DIST[0,u[:,:,1:]]>=16).all()
    left,right=np.triu_indices(8,1)
    assert (DIST[u[:,:,left],u[:,:,right]]>=9).all()
    return raw,err,count


def proposals(x,y,future):
    n=len(x)
    a,loss,cost=candidates(x,y)
    u=a.reshape(-1,18)
    words=np.concatenate([x,future],1)
    details=np.repeat(words,13,axis=0)
    reply,focus=apply(u[:,2:10],u[:,10:],u[:,1],u[:,0],details)
    paid=reply[:,:16].reshape(n,13,64)
    later=reply[:,16:].reshape(n,13,64)
    raw_y=y.reshape(n,64)
    bad=np.count_nonzero(paid!=raw_y[:,None,:],axis=2)
    assert np.array_equal(loss,np.minimum(bad,64-bad))
    # Check optimal assigned colors from each center's mismatches.
    rows=focus[:,:16].reshape(n,13,64)[:,1:]
    vals=(1-2*raw_y.astype(int))
    bins=np.arange(n*12)[:,None]*8+rows.reshape(-1,64)
    groups=np.bincount(bins.ravel(),weights=np.repeat(vals,12,axis=0).ravel(),minlength=n*12*8)
    ordered=np.sort(groups.reshape(n,12,8)[:,:,1:],2)
    ones=raw_y.sum(1)[:,None]
    best=np.minimum(ones+ordered[:,:,:4].sum(2),64-ones-ordered[:,:,-4:].sum(2))
    assert np.array_equal(loss[:,1:],best)
    thresholds=np.arange(1,16)
    mismatch=np.count_nonzero((x.reshape(n,64,1)%16>=thresholds)!=raw_y[:,:,None],axis=1)
    val=np.minimum(mismatch,64-mismatch)
    winners=np.argmin(1000*val+20*abs(thresholds-8)-thresholds,axis=1)+1
    assert np.array_equal(winners,a[:,0,0])
    logs=[]
    predictions=[]
    forecasts=[]
    scales=[]
    for i in range(n):
        # Lexicographic first encounter breaks equal adjusted losses.
        distinct={}
        for j,row in enumerate(a[i]):
            distinct.setdefault(tuple(row),j)
        energy=loss[i].astype(float)
        energy[0]-=4.
        ids=sorted(distinct.values(),key=lambda j:(energy[j],tuple(a[i,j])))
        reverse=(bad[i,ids]>32).astype('u1')
        z=later[i,ids]^reverse[:,None]
        predictions.append(z)
        delta=energy[ids]-energy[ids[0]]
        warm=np.exp(-delta/.95)
        warm=warm/warm.sum()
        cold=np.exp(-delta/.34)
        cold=cold/cold.sum()
        dynamic=(a[i,ids,1]>0).astype(float)
        mass=float(warm@dynamic)
        scale=np.array([warm,cold,np.ones(len(ids))/len(ids),warm*dynamic,warm*(1-dynamic)])
        estimates=scale@z
        estimates[3]/=max(1.e-10,mass)
        estimates[4]/=max(1.e-10,1.-mass)
        forecasts.append(np.vstack([estimates,z[0]]))
        scales.append(mass)
        checked,_,attempts,_,accepted=cost[i].tolist()
        logs.append(dict(chains=6,count=96,style=0,seed=SEED,sites=checked,accepted=accepted,
                          force=True,dividers=15,cases=attempts,stop=False,
                          ticks=64*(attempts+13+2*len(ids)),errors=loss[i].tolist(),
                          proposals=sha(a[i]),ix=ids,flip=reverse.tolist(),forecast=sha(np.packbits(z))))
    return predictions,np.array(forecasts),np.array(scales),logs


def lagged(z):
    r=np.zeros_like(z)
    r[:,:,1:]=z[:,:,:-1]
    return r


def features(x,y,future,profiles,scales):
    n=len(x)
    direction=(np.count_nonzero(y[:,:2],axis=(1,2))>=5).astype('u1')[:,None]
    t=np.where(y.reshape(n,64)==direction,-1.,1.)
    current=future.reshape(n,64)
    previous=lagged(future).reshape(n,64)
    r=x.reshape(n,64)
    d=DIST[current[:,:,None],r[:,None,:]]
    hd=d+.25*DIST[previous[:,:,None],lagged(x).reshape(n,64)[:,None,:]].clip(max=100)
    def smooth(dist,width):
        prob=np.exp(-dist/width)
        amount=prob.sum(2)
        vote=(prob*t[:,None,:]).sum(2)/(.1+amount)
        return vote,np.tanh(.5*amount)
    prior=np.broadcast_to(scales[:,None],current.shape)
    orientation=np.where(direction,-1.,1.)
    warm,cold,flat,dynamic,static,best=[(2*v-1)*orientation for v in profiles.transpose(1,0,2)]
    dynamic[prior<=1.e-10]=0.
    static[prior>=1.-1.e-10]=0.
    start=np.empty_like(warm,dtype=bool)
    start[:]=np.arange(64)%4==0
    old=lagged(warm.reshape(n,16,4)).reshape(n,64)
    old[start]=-1.
    a,b,c,d0,e=[smooth(dist,radius)for dist,radius in [(d,1.),(d,7.),(d,28.),(hd,7.),(hd,1.5)]]
    bias=np.broadcast_to(np.tanh(t.mean(1))[:,None],warm.shape)
    raw=[np.ones_like(warm),warm,cold,flat,dynamic,static,best,old,a[0],b[0],c[0],d0[0],e[0],bias]
    edge=np.minimum.reduce([current%16,15-current%16,current//16,15-current//16])
    modify=[start,prior,np.exp(-DIST[current,previous]/24.),np.exp(-DIST[current,0]/35.),
            1.-abs(warm),a[1],b[1],c[1],d0[1],np.exp(-edge/2.),abs(old),abs(b[0])]
    product=[v*f for v in (warm,flat,old,a[0],b[0],d0[0],e[0])for f in modify]
    out=np.stack(raw+modify+product,axis=-1)
    assert out.shape==(n,64,DIM)
    return out,direction


def inputs(h,b,event,full,tally):
    x,shuffle,kinds=design(h,b)
    y,pop=simulate(h,b,x)
    tally.update(pop)
    for k,v in enumerate(('uniform','cover','local')):
        tally[v]+=int((kinds==k).sum())
    assert event['b']==b and event['n']==N
    assert event['x']==x.astype('u1').tobytes().hex()
    assert event['first']==np.packbits(y[:,:16]).tobytes().hex()
    assert event['later']==np.packbits(y[:,16:]).tobytes().hex()
    assert event['shuffle']==sha(shuffle)
    assert event['orders']==3200 and event['replies']==12800 and event['moves']==44800
    assert event['proposals']==1152*N
    assert len(event['sizes'])==N and min(event['sizes'])>=1 and max(event['sizes'])<=13
    assert event['visits']==64*(N*(1152+13)+2*sum(event['sizes']))
    assert 0<=event['accepted']<=N*12*95 and event['sites']>=N*12*7
    assert event['sealed']==sha({k:v for k,v in event.items() if k not in
                                 ('later','orders','moves','replies','sealed')})
    for k in ('orders','moves','replies','proposals','visits','accepted','sites'):
        tally[k]+=event[k]
    tally['same_shuffle_tick']+=int((shuffle==np.arange(64)).sum())
    if not full:
        return
    z,q,s,l=proposals(x[:,:16],y[:,:16],x[:,16:])
    assert sha(l)==event['work'] and sha(q)==event['forecast']
    for src,k in [('visits','ticks'),('sites','sites'),('accepted','accepted')]:
        assert sum(r[k]for r in l)==event[src]
    assert event['sizes']==list(map(len,z))
    f,d=features(x[:,:16],y[:,:16],x[:,16:],q,s)
    p=q[:,0]
    assert sha(f)==event['features'] and sha(p)==event['mass'] and sha(d)==event['orientation']
    return f,d,p,y[:,16:].reshape(N,-1),shuffle,z


def update(state,row,track):
    x,d,p,u,order,_=row
    design=x.reshape(-1,DIM)
    labels=np.where(u==d,-1.,1.)
    altered=labels[np.arange(len(labels))[:,None],order]
    w=np.maximum(2*p*(1-p),0.).ravel()
    assert w.min()>=0 and w.max()<=.5
    track['ticks']+=len(w)
    track['positive_weight']+=int((w>1.e-12).sum())
    track['weight']+=float(w.sum())
    track['changed_bit']+=int((labels!=altered).sum())
    y=np.hstack([design,labels.reshape(-1,1),altered.reshape(-1,1)])
    # Shared BLAS contraction order to check exact parameter and parent hashes.
    state[0]+=design.T@(y*w[:,None])
    state[1]+=design.T@y
    return state


def solve(state,track):
    out=[]
    for g,t in ((0,0),(1,0),(0,1)):
        data=state[g]
        lam=.0002*max(1.,data[0,0])
        v=data[:,:DIM]+np.diag(np.full(DIM,lam))
        b=data[:,DIM+t]
        est=np.linalg.solve(v,b)
        error=max(abs(v@est-b))/max(1.,abs(b).max())
        track['normal_residual']=max(track['normal_residual'],float(error))
        assert error<1.e-10
        out.append(est)
    return np.stack(out)


def validation(row,theta):
    x,d,_,y,_,outputs=row
    if theta.any():
        forecast=(x@theta.T)*np.where(d,-1.,1.)[:,:,None]
        p=forecast.clip(-1,1)
    else:
        p=np.zeros((*x.shape[:2],len(theta)))
    logs=[]
    for i,models in enumerate(outputs):
        scores=((models.astype(float)*2-1)@p[i])/64
        choice=np.argmax(scores,axis=0)
        correct=np.count_nonzero(models==y[i],axis=1)/64
        logs.append(dict(ids=choice.tolist(),score=correct[choice].tolist(),
                         first=float(correct[0]),best=float(correct.max()),utilities=sha(scores)))
    return dict(rows=logs,mean=np.asarray([z['score']for z in logs]).mean(0).tolist(),
                first=float(np.mean([z['first']for z in logs])),best=float(np.mean([z['best']for z in logs])))


def bill(prices):
    for p in prices:
        assert set(p)=={'cpu','wall','kib'} and all(np.isfinite(v) and v>=0 for v in p.values())
        assert type(p['kib']) is int and p['kib']>0
    return {k:f(v[k] for v in prices) for k,f in [('cpu',sum),('wall',sum),('kib',max)]}


def audit(h,stops):
    tic=time.process_time()
    with gzip.open(ROOT/f'practice-{h}.json.gz') as fh:
        history=json.load(fh)
    assert history['h']==h and len(history['receipts'])==101
    tally=Counter()
    work=Counter()
    previous=sha(['snap',h])
    gram=np.zeros((2,DIM,DIM+2))
    selected={}
    cumulative=[]
    for b,row in enumerate(history['receipts']):
        assert (h,b)==(row['h'],row['b'])
        costs=row['cost']
        cumulative.append(costs)
        valid=(b in (0,1,10,100))
        assert (row['validation'] is not None)==valid
        v=inputs(h,b,row['event'],b<=stops,tally)
        if b==0:
            hold=v
        if b<=stops:
            assert previous==row['parent']
            if b:
                update(gram,v,work)
            fit=solve(gram,work)
            assert sha(gram)==row['stat'] and sha(fit)==row['model'],(h,b,'fit')
            previous=sha(dict(row,state=gram.astype('<f8').tobytes().hex()))
            if valid:
                assert validation(hold,fit)==row['validation'],(h,b,'validation')
        if valid:
            selected[b]=row['validation']['mean']
    if stops==100:
        assert previous==history['end']
    cost=bill(cumulative+history['extra'])
    assert cost==history['cost']
    return dict(paid=tally,fit=work,validated=selected,training_batches_replayed=stops,
                last_commit=previous,price=cost,resumes=len(history['extra']),
                evidence=sha(history),read_seconds=time.process_time()-tic)


if __name__=='__main__':
    import sys
    h=int(sys.argv[1])
    result=audit(h,int(sys.argv[2]) if len(sys.argv)>2 else 100)
    print(json.dumps(result,sort_keys=True,indent=1))
