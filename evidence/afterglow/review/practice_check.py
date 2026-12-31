"""Recover and challenge the training archive from the declared draw law.

Only raw practice receipts are read. No producer imports, private checkpoint
or study outcomes are needed.
"""
from binascii import hexlify
from collections import Counter
import ctypes
import gzip
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import numpy as np


def check(ok, label):
    if not ok:
        raise ValueError(label)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()


def digest(value):
    return sha256(value if isinstance(value,bytes) else canonical(value)).hexdigest()


def seal(values):
    # Stream canonical hex fields to avoid a second large object.
    c=sha256()
    c.update(b'{')
    for n,k in enumerate(sorted(values)):
        if n:
            c.update(b',')
        c.update(canonical(k)+b':"')
        c.update(hexlify(np.ascontiguousarray(values[k])))
        c.update(b'"')
    c.update(b'}')
    return c.hexdigest()


def reader():
    so=ctypes.CDLL(os.environ.get('AFTERGLOW_PRACTICE_LIB','work/.cache/afterglow/practice_read.so'))
    so.read_orders.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*3
    so.read_orders.restype=None
    def run(a,x):
        b=np.ascontiguousarray(a,dtype=np.int32)
        w=np.ascontiguousarray(x,dtype=np.int32)
        check(b.ndim==w.ndim==3 and b.shape[2]==86 and b.shape[0]==w.shape[0]
              and w.shape[2]==6 and 0<=w.min()<=w.max()<1024
              and 0<=b.min()<=b.max()<=4,'native dimensions')
        answers=np.empty((len(b),b.shape[1],6*w.shape[1]),np.int32)
        so.read_orders(len(b),b.shape[1],w.shape[1],b.ctypes.data,w.ctypes.data,answers.ctypes.data)
        return answers
    return run


def draw_context(h,k):
    rng=np.random.default_rng([673945,h,k])
    w=rng.integers(1024,size=(100,8,6))
    w[:,0,:]=31
    w[:,1,:]=[31]*5+[1023]
    w[:,5,:]=w[:,4,:]
    w[:,5,0]=np.bitwise_xor(w[:,5,0],2**(5+rng.integers(5,size=100)))
    return w,rng


def device(h,k,x):
    """Vectorized reference under the public practice input law."""
    r=np.random.default_rng([804261,h,k])
    n=len(x)
    wires=np.argsort(r.random((n,5)))
    speed=r.integers(1,4,(n,5))
    ring=np.argsort(r.random((n,5)))
    incoming=np.take_along_axis(ring,(np.argsort(ring)-1)%5,axis=1)
    ix=np.arange(n)[:,None]
    cursor=np.zeros(n,int)
    for step in range(5):
        cursor=incoming[np.arange(n),cursor]
        check(bool(np.all(cursor==0) if step==4 else np.all(cursor!=0)),'ring length')
    trail=r.integers(2,size=(n,1))
    gain=r.uniform(.85,1.15,size=(n,1,1)) * np.where(r.integers(2,size=(n,1,1)),-1,1)
    bias=r.uniform(-2,2,size=(n,1,1))
    noise=r.normal(0,.8,size=(2,n,4,6))
    z=np.zeros_like(x)
    # Evaluate all eight orders simultaneously and reset their histories.
    u=np.zeros((n,8,5),int)
    prev=u
    for t in range(6):
        c=x[:,:,t,None]
        old=np.take_along_axis(prev,incoming[:,None,:],axis=2)
        drive=((c//32)>>wires[:,None,:])&1
        f=np.where(trail[:,None,:],(u+old+1)//2,u)
        prev,u=u,((4-speed[:,None])*f+2)//4+speed[:,None]*drive*2
        z[:,:,t]=np.sum(np.where(c&(1<<np.arange(5)),u,0),axis=-1)
    return gain*z+bias+np.hstack(noise),z,int(trail.sum())


def adjust(raw,y):
    y=y.reshape(len(y),1,-1)
    c=raw.mean(-1,keepdims=True)
    d=y.mean(-1,keepdims=True)
    design=raw-c
    ss=(design**2).sum(-1,keepdims=True)
    xy=(design*(y-d)).sum(-1,keepdims=True)
    slope=np.divide(xy,ss,where=ss>0,out=np.zeros_like(xy))
    return np.concatenate((slope,d-slope*c),axis=-1)


def apply(h,z):
    return h[...,0:1]*z+h[...,1:2]


def bank(rng,simulate,x,y,log):
    maps=np.asarray(list(permutations(range(5))),dtype=np.int32)
    route=maps[rng.integers(120,size=(100,128))]
    speed=rng.integers(1,4,size=(100,128,5))
    older=(rng.integers(1,5,size=(100,128,5))+np.arange(5))%5
    older[:,0::2]=0
    types=np.broadcast_to(2+(np.arange(128)&1),(100,128))[:,:,None]
    a=np.concatenate([types]+[route,speed]*8+[older],axis=-1).astype('i4')
    check(digest(a.tobytes())==log['source']['hypotheses'],'initial population')
    z=simulate(a,x)
    err=apply(adjust(z,y),z)-y.reshape(100,1,24)
    sse=np.sum(np.square(err),axis=-1)
    use=sse.argmin(axis=-1)
    check(digest(sse.tobytes())==log['source']['scores'] and
          np.array_equal(use,log['source']['selection']),'initial choice')
    anchor=a[np.arange(100),use]
    check(digest(anchor.tobytes())==log['anchor'],'anchor')
    # Lexicographic rank-unrank of unequal ordered endpoints.
    ids=rng.integers(20,size=(100,24))
    j=ids//4
    k=(ids%4)+(ids%4>=j)
    op=rng.integers(np.where(anchor[:,0:1]==3,5,2),size=(100,24))
    action=np.stack([np.zeros_like(ids),j,k,op],axis=2)
    check(digest(action.tobytes())==log['edits'],'edit choices')
    models=np.repeat(anchor[:,None,:],73,axis=1)
    row=np.arange(100)[:,None]
    step=np.arange(1,25)
    for block in (step,step+48):
        models[row,block,1+j]=anchor[row,1+k]
        models[row,block,1+k]=anchor[row,1+j]
    use_old=op>=2
    index=np.where(use_old,81+j,6+j)
    v=anchor[row,index]
    # Enumerate the four possible neighbor sites in cyclic order.
    cycle=(j[...,None]+np.arange(1,5))%5
    pos=(cycle==v[...,None]).argmax(-1)
    tap=cycle[row,np.arange(24),(pos+op-1)%4]
    new=np.where(use_old,tap,((v-1)+(op+1))%3+1)
    check(np.all(new!=v) and np.all((~use_old)|(new!=j)),'second edit')
    models[row,step+24,index]=new
    models[row,step+48,index]=new
    expected=[2]*24+[1]*24+[3]*24
    check(np.all((models[:,1:]!=models[:,:1]).sum(-1)==expected),'intervention size')
    check(digest(models.tobytes())==log['graphs'],'block')
    return models,op


def triangular(e):
    return np.clip(1.-np.abs(e)/8,0.,None)


def descriptors(raw,future,op,y,models):
    h=adjust(raw,y)
    fit=apply(h,raw)
    pred=apply(h,future)
    residual=fit-y.reshape(100,1,-1)
    mse=(residual**2).mean(-1)
    anchor_mse=np.broadcast_to(mse[:,0:1],mse.shape)
    reduction=anchor_mse-mse
    q=triangular(residual).mean(-1)
    strength=np.abs(h[:,:,0])
    delta_z=(raw-raw[:,:1])[:,:,12:]
    supported=delta_z!=0
    n=np.clip(supported.sum(-1),1,None)
    gain=(q-q[:,0:1])*10
    expected=np.abs(pred-pred[:,:1])
    benefit=(np.abs(residual[:,0:1])-np.abs(residual))[:,:,12:]
    terms=[np.ones(q.shape),models[:,:,0]==3,
           strength,strength-strength[:,0:1],np.abs(h[:,:,1])/4,
           np.log1p(anchor_mse),np.log1p(mse),np.log1p(anchor_mse)-np.log1p(mse),
           gain,np.log1p(np.abs(reduction))*np.sign(reduction),
           np.abs(delta_z).sum(-1)/n/4,supported.mean(-1),np.log1p(n),
           np.where(supported,benefit,0.).sum(-1)/n,
           expected.mean(-1),expected.max(-1)/4,(np.square(residual)>4).mean(-1)]
    terms += [terms[a]*terms[b] for a in (7,8,9,13,14) for b in (1,5,11,14)]
    cols=np.stack(terms,-1)
    first=cols[:,1:25]
    second=cols[:,25:49]
    both=cols[:,49:]
    p=delta_z[:,1:25]
    v=delta_z[:,25:49]
    u=delta_z[:,49:]
    def interaction(column):
        return both[:,:,column]-first[:,:,column]-second[:,:,column]
    extras=np.stack((op>1,(u!=p+v).mean(-1),
                     ((p!=0)&(v!=0)).mean(-1),((p!=0)&(u==0)).mean(-1),
                     ((p==0)&(v==0)&(u!=0)).mean(-1),interaction(8),
                     first[:,:,8]*second[:,:,8],interaction(13)),axis=-1)
    joint=np.concatenate((both,first,second,extras),axis=-1)
    return dict(pair=joint,one=first,two=second,paid=gain[:,49:]/10,
                reduction=reduction[:,49:],loss=mse,head=h,pred=fit,later=pred)


def labels(pred,y):
    value=triangular(pred-y.reshape(100,1,24)).mean(-1)
    return value[:,0],(value[:,1:]-value[:,:1]).reshape(100,3,24).transpose(1,0,2)


def read_batch(h,k,log,simulate,totals):
    x,r=draw_context(h,k)
    check(log['b']==k and x.astype('<i2').tobytes().hex()==log['x'],'draw')
    replies,truth,ntrail=device(h,k,x)
    paid=np.frombuffer(bytes.fromhex(log['paid']),'<f8').reshape(100,4,6)
    check(np.array_equal(replies[:,:4],paid),'paid readings')
    models,op=bank(r,simulate,x[:,:4],paid,log)
    measured=simulate(models,x[:,:4])
    future=simulate(models,x[:,4:])
    f=descriptors(measured,future,op,paid,models)
    check(digest(f['later'].tobytes())==log['forecast'],'forecasts')
    check(seal(f)==log['features'],'feature digest')
    pre={k:log[k] for k in ('b','x','paid','source','anchor','edits','graphs','features','forecast')}
    check(digest(pre)==log['pre'],'commitment')
    # Consume the later paid block only after reconstructing the commitment.
    answers=np.frombuffer(bytes.fromhex(log['reply']),'<f8').reshape(100,4,6)
    check(np.array_equal(answers,replies[:,4:]),'later readings')
    base,returns=labels(f['later'],answers)
    _,swapped=labels(f['later'],answers[(np.arange(100)+1)%100])
    check(digest(returns.tobytes())==log['credit'] and digest(swapped.tobytes())==log['swap'],'labels')
    check(log['base']==float(base.mean()) and
          log['interaction']==float(np.abs(returns[2]-returns[0]-returns[1]).mean()),'utility')
    totals['cases']+=100
    totals['trail']+=ntrail
    totals['old_edits']+=int((op>1).sum())
    totals['unique_joint_programs']+=sum(len({a.tobytes()for a in panel})for panel in models[:,49:])
    totals['holes_joint']+=int(np.sum(f['pair'][:,:,11]==0))
    totals['no_paid_raw_any']+=int((np.max(f['pair'][:,:,[11,48,85]],axis=-1)==0).sum())
    totals['nonadditive_raw']+=int(np.sum(f['pair'][:,:,112]>0))
    totals['changed_first_only']+=int((truth[:,4,1:]==truth[:,5,1:]).all(1).sum())
    totals['new_positive']+=int(np.sum(returns[2]>0))
    totals['new_negative']+=int(np.sum(returns[2]<0))
    totals['new_zero']+=int(np.sum(returns[2]==0))
    return f,returns,base,swapped


def zero():
    return {k:np.zeros((n,n+2))for k,n in (('joint',119),('single',37))}


def step(state,case):
    f,z,_,u=case
    for index,field,kind in ((2,'pair','joint'),(0,'one','single'),(1,'two','single')):
        a=f[field].reshape(2400,-1)
        y=np.stack([z[index],u[index]],axis=-1).reshape(2400,2)
        state[kind][:,:-2]+=np.matmul(a.T,a)
        state[kind][:,-2:]+=np.matmul(a.T,y)
    return state


def solve(state):
    coeff={}
    residuals=[]
    for k,t in state.items():
        gram=t[:,:-2].copy()
        check(np.array_equal(gram,gram.T),'gram symmetry')
        gram.flat[::len(t)+1]+=3.
        y=t[:,-2:]
        beta=np.linalg.solve(gram,y)
        coeff[k]=beta
        normal=gram@beta-y
        residuals.append(float(np.max(np.abs(normal))/(1+np.max(np.abs(y)))))
    check(max(residuals)<1e-11,'ridge first order')
    return coeff,max(residuals)


def evaluate(coeff,valid):
    f,y,base,_=valid
    z=y[2]
    joint=f['pair']@coeff['joint']
    separate=(f['one']+f['two'])@coeff['single']
    scores=dict(learned=joint[:,:,0],shuffled=joint[:,:,1],marginal=separate[:,:,0],
                paid=f['paid'],likelihood=f['reduction'])
    rows={}
    for name,gain in scores.items():
        rounded=np.round(gain,12)
        best=rounded.argmax(-1)
        keep=rounded[np.arange(100),best]<=0
        outcome=np.where(keep,0.,z[np.arange(100),best])
        rows[name]=dict(loss=float(np.square(z-gain).mean()),gain=float(outcome.mean()),
                        count=int((~keep).sum()),chosen=np.where(keep,0,best+1).tolist(),
                        returns=outcome.tolist())
    ceiling=np.maximum(z.max(axis=1),0.).mean()
    return dict(base=float(base.mean()),ceiling=float(ceiling),
                zero=float(np.square(z).mean()),rows=rows)


def recover(h,simulate,root):
    archive=json.loads(gzip.decompress((root/('practice-%d.json.gz'%h)).read_bytes()))
    check(archive['h']==h and len(archive['events'])==100,'history membership')
    check(len(archive['bills'])==101,'billing')
    bills=[archive['setup'],*archive['bills']]
    check(all(min(r.values())>=0 for r in bills),'negative charge')
    cost={k:sum(r[k]for r in bills) for k in ('cpu','wall')}
    cost['kib']=max(r['kib']for r in bills)
    check(cost==archive['cost'],'sum of bills')
    check((archive['orders'],archive['moves'])==(80800,1131200),'practice price')
    vt=Counter()
    dataset=read_batch(h,100,archive['valid'],simulate,vt)
    last=digest(archive['valid'])
    train=Counter()
    state=zero()
    stats=[]
    checks={}
    ids={}
    for b in range(101):
        batch=archive['events'][b-1] if b else {}
        if b:
            state=step(state,read_batch(h,b-1,batch,simulate,train))
        params,res=solve(state)
        stats.append(res)
        key=str(b)
        s=seal(state)
        a=seal(params)
        if b:
            check(s==batch['stat'] and a==batch['parameter'],'update')
        v={}
        if b in (0,1,10,100):
            v=evaluate(params,dataset)
            checks[key]=v
            ids[key]=a
        snap=dict(h=h,b=b,parent=last,bill=archive['bills'][b],event=batch,
                  state={k:t.tobytes().hex() for k,t in state.items()},
                  stat=s,parameter=a,validation=v)
        last=digest(snap)
    check(archive['params']==ids,'published stops')
    check(archive['validation']==checks,'validation choices')
    check(last==archive['end'],'checkpoint chain')
    metrics={k:dict(ceiling=round(v['ceiling'],7),base=round(v['base'],7),
                    rows={name:[round(w['loss'],9),round(w['gain'],8),w['count']]
                          for name,w in v['rows'].items()}) for k,v in checks.items()}
    return dict(history=h,train=dict(train),valid=dict(vt),stops=metrics,
                end=last,ridge_bound=bool(max(stats)<1e-11),cost=cost)


if __name__=='__main__':
    import sys
    root=Path('afterglow')
    which=[int(q)for q in sys.argv[1:]]or list(range(8))
    simulator=reader()
    out=[]
    for h in which:
        out.append(recover(h,simulator,root))
        print('checked',h,file=sys.stderr,flush=True)
    print(canonical(out).decode())
