"""One-thread reconstruction of joint-connection practice, using only public draws."""
import argparse
from collections import Counter
from hashlib import sha256
import gzip
import json
import math
import os
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

SIZE=20
GROUPS=range(692200,692208)
MODES=('true','repeat','shift')
RELEASES=(0,100,1000,10000)


def check(test,label):
    if not test:
        raise ValueError(str(label))


def seal(*values):
    h=sha256()
    for value in values:
        h.update(np.asarray(value,dtype='<f8').tobytes(order='C'))
    return h.hexdigest()


def canon(z):
    return json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def rng(*key):
    return np.random.Generator(np.random.PCG64(key))


def transition(s,m):
    dest=0
    for i in range(6):
        if s&(1<<(i//2)) and m&(1<<i):
            dest|=1<<((i//2+i%2)%3)
    return dest


LOOKUP=np.array([[transition(s,m) for m in range(64)] for s in range(8)])


def source(g,start):
    draw=rng(845032,g,start)
    width=int(draw.integers(3,5))*6
    p=np.argsort(draw.random((SIZE,width)),axis=1)
    delay=np.array([0,0,1,2])[draw.integers(4,size=SIZE)]
    flip=draw.integers(2,size=SIZE)
    return p,delay,flip


def reply(install,x):
    # Time substitution at the masked edge inputs. A delayed route uses
    # tick t-1 for all layers before the boundary, including the first.
    p,delay,flip=install
    s=np.full(x.shape,7,dtype=np.int64)
    previous=np.roll(x,1,axis=-1)
    previous[:,:,0]=0
    for layer in range(p.shape[1]//6):
        feed=np.where((delay>layer)[:,None,None],previous,x)
        gates=0
        for j in range(5,-1,-1):
            gates=(gates<<1)|((feed>>p[:,6*layer+j,None,None])&1)
        s=LOOKUP[s,gates]
    return (s!=0).astype('i8')^flip[:,None,None]


def to_masks(binary):
    return binary.astype('i8')@(1<<np.arange(binary.shape[-1]))


def support(g,start,install,stats):
    d=install[0].shape[1]
    r=rng(935115,g,start)
    x=r.integers(1<<d,size=(SIZE,16,8))
    x[:,0,:]=0
    x[:,1,:]=np.left_shift(1,np.arange(8))
    style=r.integers(3,size=SIZE)
    rows=np.flatnonzero(style==1)
    prob=r.uniform(.25,.72,(len(rows),14,1,1))
    x[rows,2:]=to_masks(r.random((len(rows),14,8,d))<prob)
    first=x[:,:9]
    paid=reply(install,first)
    usable=paid[:,:,1:]!=paid[:,0,0,None,None]
    candidates=r.random((SIZE,9,7))*usable
    row,tick=np.divmod(np.argmax(candidates.reshape(SIZE,-1),1),7)
    selected=first[np.arange(SIZE)[:,None],row[:,None],tick[:,None]+np.arange(2)]
    empty=~usable.any((1,2))
    selected[empty]=(1<<d)-1
    masks=to_masks(r.random((SIZE,7,8,d))<.85)
    take=style==2
    x[take,9:]=masks[take]&selected[take][:,None,np.arange(8)%2]
    y=np.concatenate([paid,reply(install,x[:,9:])],axis=1)
    stats['thin_no_positive']+=int((take&empty).sum())
    for j,label in enumerate(('iid','density','thin')):
        stats[label]+=int((style==j).sum())
    return x,y


def pair_draw(r,d,shape):
    i=r.integers(2*d,size=shape)
    j=r.integers(2*d-1,size=shape)
    return i,j+(j>=i)


def pair_id(i,j,d):
    return np.minimum(i,j)*(2*d)+np.maximum(i,j)


def payoff(g,start,install,indices,stats):
    d=install[0].shape[1]
    r=rng(935116,g,start)
    # Join each consecutive pair into one 2d-bit integer before intervening.
    masks=r.integers(1<<d,size=(SIZE,8,1,4,2))
    base=masks[...,0]|(masks[...,1]<<d)
    raw=pair_draw(r,d,base.shape)
    joined=base
    for j,position in enumerate(raw):
        shift=r.integers(2,size=base.shape)
        levels=((np.arange(4)>>j)&1)[None,None,:,None]^shift
        joined=(joined&~(1<<position))|(levels<<position)
    check(np.all((joined^joined[:,:,:1])&~((1<<raw[0])|(1<<raw[1]))==0),'background')
    check(np.all(np.diff(np.sort(joined,axis=2),axis=2)>0),'four settings')
    ordered=np.stack([joined&((1<<d)-1),joined>>d],-1).reshape(SIZE,32,8)
    x=np.concatenate([ordered,r.integers(1<<d,size=ordered.shape)],axis=1)
    # Counting overlap is evaluator-only. In offer coordinates current comes first.
    ii,jj=indices
    keys=pair_id(ii,jj,d)
    toggles=pair_id(*[(v+d)%(2*d) for v in raw],d).reshape(SIZE,32)
    overlap=keys[:,:,None]==toggles[:,None,:]
    stats['offer_draws']+=keys.size
    stats['factorials']+=toggles.size
    stats['offered_directly_toggled']+=int(overlap.any(2).sum())
    stats['matching_factorials']+=int(overlap.sum())
    stats['no_offer_match']+=int((~overlap.any((1,2))).sum())
    y=reply(install,x)
    contrasts(install,raw,joined,y,overlap,stats)
    return x,y


def rows(x,y,d,sign):
    b=2*((x[...,None]>>np.arange(d))&1)-1
    design=np.concatenate([b[:,:,1:],b[:,:,:-1]],axis=3).reshape(len(x),-1,2*d).astype(float)
    target=((y.astype('i8')^sign)*2-1)
    return design,target[:,:,1:].reshape(len(x),-1),target[:,:,0]


def features(x,y,d,ii,jj):
    u,t,initial=rows(x,y,d,y[:,:1,:1])
    b,n,w=u.shape
    density=u.reshape(b,n,2,d).sum(-1)/np.sqrt(d)
    offset=density.mean(1)
    centered=density-offset[:,None]
    avg=t.mean(1)
    rhs=t-avg[:,None]
    xt=centered.transpose(0,2,1)
    beta=np.linalg.solve(xt@centered+np.diag([5.,5.]),xt@rhs[:,:,None]).squeeze(-1)
    err=rhs-(centered*beta[:,None]).sum(2)
    head=np.column_stack([np.repeat(d/6-3.5,b),avg,initial.mean(1),
                          np.all(initial==-1,axis=1),beta,density.std(1),offset])
    avg_u=u.mean(1)
    main=(u*t[:,:,None]).mean(1)*3
    residual=(u*err[:,:,None]).mean(1)*5
    other=np.arange(w)
    other=(other+d)%w
    body=np.stack([np.broadcast_to(np.arange(w)>=d,(b,w)),avg_u,main,residual,
                   avg_u[:,other],main[:,other],residual[:,other]],axis=2)
    raw=(u*t[:,:,None]).swapaxes(1,2)@u/n
    detrended=(u*err[:,:,None]).swapaxes(1,2)@u/n
    joint=u.swapaxes(1,2)@u/n
    lookup=np.arange(b)[:,None]
    extra=np.stack([joint[lookup,ii,jj],4*raw[lookup,ii,jj],8*detrended[lookup,ii,jj],
                    8*detrended[lookup,other[ii],other[jj]],
                    4*(detrended[lookup,other[ii],jj]+detrended[lookup,ii,other[jj]]),
                    ii%d==jj%d],axis=2)
    def expand(cols):
        return np.repeat(head[:,None],cols,axis=1)
    left,right=body[lookup,ii],body[lookup,jj]
    return (head[:,None],np.concatenate([expand(w),body],axis=2),
            np.concatenate([expand(ii.shape[1]),left+right,abs(left-right),extra],axis=2))


def credit(x,y,d,ii,jj,orientation):
    # Direct signed agreements. Integer sums avoid forming all 2d by 2d products.
    u,t,_=rows(x,y,d,orientation)
    width=t.shape[1]
    q=u.astype(np.int8)
    signed=q*t[:,:,None]
    lookup=np.arange(len(x))[:,None]
    left=signed.swapaxes(1,2)[lookup,ii]
    right=q.swapaxes(1,2)[lookup,jj]
    degree2=(left*right).sum(2)/width
    return t.sum(1,keepdims=True)/width,signed.sum(1)/width*np.sqrt(d),degree2*d


def initial(group):
    random=rng(480288,group)
    arrays=[]
    for width in (10,17,30):
        arrays.extend([random.normal(scale=.15,size=(width,24)),np.zeros(24),
                       random.normal(scale=.04,size=(24,1))])
    return arrays,[np.zeros_like(v) for v in arrays],[np.zeros_like(v) for v in arrays]


def forward(f,weights):
    hidden=[]
    guesses=[]
    for j,columns in enumerate(f):
        left,offset,right=weights[3*j:3*j+3]
        u=columns.reshape(-1,columns.shape[-1])
        h=np.tanh(u@left+offset)
        guesses.append((h@right).reshape(columns.shape[:2]))
        hidden.append(h)
    return guesses,hidden


def reverse(f,target,weights):
    forecast,activation=forward(f,weights)
    errors=[]
    gradients=[]
    for j,(x,true,y,h) in enumerate(zip(f,target,forecast,activation)):
        diff=y-true
        errors.append(float((diff*diff).mean()))
        dy=diff.reshape(-1,1)*2/diff.size
        dz=(dy*weights[3*j+2][:,0])*(1-h*h)
        gradients.extend([x.reshape(-1,x.shape[-1]).T@dz,dz.sum(0),h.T@dy])
    return errors,gradients


def advance(f,t,state,step):
    params,momentum,squares=state
    loss,grads=reverse(f,t,params)
    for w,m,s,deriv in zip(params,momentum,squares,grads):
        m[:]=.9*m+.1*deriv
        s[:]=.999*s+(.001*deriv)*deriv
        h=m/(1-.9**step)
        denom=np.sqrt(s/(1-.999**step))+1e-8
        w-=.004*h/denom
    return loss


def contrasts(install,raw,joined,y,overlap,stats):
    # One coefficient per adjacent pair. Analyze the second tick only,
    # with all four crossed settings on an identical background.
    p,delay,flip=install
    d=p.shape[1]
    a,b=raw
    parity=1-2*(((joined>>a)^(joined>>b))&1)
    truth=2*(y[:,:32,1::2].reshape(SIZE,8,4,4)^flip[:,None,None,None])-1
    coefficient=(parity*truth).sum(2)
    # A monotone two-input binary response on fixed other settings can
    # produce AND, OR, a constant or a single literal, never XOR/XNOR.
    check(np.isin(coefficient,[-2,0,2]).all(),'signed contrast')
    # Evaluator-only role check. No installation state enters the model.
    layer=np.argsort(p,axis=1)//6
    both=np.ones((SIZE,8,4),dtype=bool)
    for v in raw:
        role=v[:,:,0]
        is_early=layer[np.arange(SIZE)[:,None,None],role%d]<delay[:,None,None]
        both&=is_early==(role<d)
    check(not np.any(coefficient[~both]),'irrelevant exposure')
    match=overlap.any(1).reshape(coefficient.shape)
    stats['role_consistent']+=int(both.sum())
    stats['distinct_factorials_matched']+=int(match.sum())
    for value,name in [(0,'zero'),(2,'and'),(-2,'or')]:
        stats['contrast_'+name]+=int((coefficient==value).sum())
        stats['matched_'+name]+=int(((coefficient==value)&match).sum())


def receipt(g,r,states,memory,stats):
    start=r['start']
    install=source(g,start)
    d=install[0].shape[1]
    check(r['d']==d and d in (18,24),'depth')
    stats['devices_d'+str(d)]+=SIZE
    x,y=support(g,start,install,stats)
    ij=pair_draw(rng(70098,g,start),d,(SIZE,64))
    f=features(x,y,d,*ij)
    forecast,_=forward(f,states['true'][0])
    check(seal(*forecast)==r['forecast'],('forecast',g,start))
    u,v=payoff(g,start,install,ij,stats)
    check(seal(x,y,u,v)==r['tape'],('evidence',g,start))
    t=credit(u,v,d,*ij,y[:,:1,:1])
    check(seal(*ij,*f,*t)==r['binding'],('reward',g,start))
    if start<100:
        memory[start]=(f,t)
    check(set(r['mode'])==set(MODES),'mode coverage')
    for name in MODES:
        a,b=f,t
        if name=='shift':
            b=tuple(w[np.arange(SIZE)-1] for w in t)
        elif name=='repeat':
            a,b=memory[start%100]
        result=r['mode'][name]
        # The forecast precedes both updates. Stage remains chronological.
        for j in (0,1):
            loss=advance(a,b,states[name],start//SIZE*2+j+1)
            check(loss==result['loss'][j],('loss',g,start,name,j,loss,result['loss'][j]))
        check(seal(*states[name][0])==result['weights'],('weights',g,start,name))
    return forecast,t


def replay_history(r,folder=None):
    g=r['g']
    logs=r['log']
    check([z['start'] for z in logs]==list(range(0,10000,SIZE)),('order',g))
    check([r[k] for k in ('orders','moves','bits','replies')]==
          [10000*80*f for f in (1,26,240,8)],'price')
    states={m:initial(g) for m in MODES}
    def signature():
        return {m:seal(*states[m][0]) for m in MODES}
    check(set(r['snapshots'])==set(map(str,RELEASES)) and
          r['snapshots']['0']==signature(),'initial')
    stats=Counter()
    memory={}
    prev=None
    results=[]
    for j,row in enumerate(logs):
        n=(j+1)*SIZE
        forecast,t=receipt(g,row,states,memory,stats)
        # Compare signed squared-error improvement against zero on the paid
        # parity observations. Degree scaling is restored here.
        scale=(1,np.sqrt(row['d']),row['d'])
        contribution=[]
        for predicted,target,s in zip(forecast,t,scale):
            v=(2*predicted*target-predicted**2)/(s*s)
            contribution.append(float(v.mean()))
        results.append(contribution)
        if n in RELEASES:
            check(signature()==r['snapshots'][str(n)],('snapshot',g,n))
        if folder is not None and n%100==0:
            file=(folder/str(g)/f'{n}.json').read_bytes()
            checkpoint=json.loads(file)
            check([checkpoint[k] for k in ('g','n','prev','logs')]==
                  [g,n,prev,logs[j-4:j+1]],('checkpoint',g,n))
            for m,state in states.items():
                for values,archived in zip(state,checkpoint['src'][m],strict=True):
                    check(seal(*values)==seal(*archived),('moments',g,n,m))
            if n==100:
                for start,(feat,targets) in memory.items():
                    a,b=checkpoint['memory'][str(start)]
                    check(seal(*a,*b)==seal(*feat,*targets),('stored cycle',g,start))
            prev=sha256(file).hexdigest()
    check(sum(stats[k] for k in ('iid','density','thin'))==10000,'size')
    check(stats['factorials']==sum(stats['contrast_'+v] for v in ('and','or','zero')),
          'contrast count')
    v=np.asarray(results)
    spans={'first100':v[:5],'next900':v[5:50],'tail9000':v[50:]}
    return dict(g=g,counts=stats,releases=sha256(canon(r['snapshots'])).hexdigest(),
        empirical_gains={k:t.mean(0).tolist() for k,t in spans.items()})


def load(path):
    raw=gzip.decompress(path.read_bytes())
    data=json.loads(raw)
    check(canon(data)==raw and [z['g'] for z in data]==list(GROUPS),'archive')
    return data


def report(data,results):
    stats=Counter()
    for r in results:
        stats.update(r['counts'])
    phases={k:[] for k in ['cost','fc','settle',*MODES]}
    for history in data:
        for row in history['log']:
            for key in phases:
                fee=row['mode'][key]['cost'] if key in MODES else row[key]
                check(set(fee)=={'cpu','wall','kib'} and
                      all(t>=0 and math.isfinite(t) for t in fee.values()) and fee['kib']>0,'meter')
                phases[key].append(fee)
    charges={k:dict(cpu=math.fsum(z['cpu'] for z in group),wall=math.fsum(z['wall'] for z in group),
                    peak_kib=max(z['kib'] for z in group)) for k,group in phases.items()}
    return dict(archive=sha256(canon(data)).hexdigest(),observations=stats,charges=charges,
                batches=4000,updates=24000,forecast_values=sum(
                    SIZE*(1+64+2*t['d']) for row in data for t in row['log']),
                price={k:sum(v[k] for v in data) for k in ('orders','moves','bits','replies')},
                histories=results)


if __name__=='__main__':
    import sys
    a=argparse.ArgumentParser()
    a.add_argument('--archive',type=Path,default=Path('conduit/practice.json.gz'))
    a.add_argument('--checkpoints',type=Path)
    args=a.parse_args()
    data=load(args.archive)
    log=[]
    for row in data:
        log.append(replay_history(row,args.checkpoints))
        print('verified',row['g'],file=sys.stderr,flush=True)
    print(canon(report(data,log)).decode())
