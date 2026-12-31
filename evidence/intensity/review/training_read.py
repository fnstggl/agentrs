"""Independent reconstruction of one-axis practice, proposed replacements and rank updates."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np

HISTORIES=range(611300,611308)
MODES=('true','shift','repeat')
BATCH=20
NOISE=160.


def check(ok,label):
    if not ok:
        raise AssertionError(label)


def seal(*arrays):
    digest=sha256()
    for x in arrays:
        digest.update(np.asarray(x,dtype='<f8').tobytes())
    return digest.hexdigest()


def canonical(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def generate(g,start):
    settings=np.empty((BATCH,32,8,12),dtype='i8')
    answers=np.empty((BATCH,32,8))
    for j in range(BATCH):
        choose=np.random.default_rng([816118,g,start+j])
        pulses=choose.integers(4096,size=(32,8))
        uniforms=choose.random((7,8))
        for t in range(7):
            prev=pulses[-8:,t]
            repeat=uniforms[t]<.4
            reverse=(uniforms[t]>=.4)&(uniforms[t]<.7)
            pulses[-8:,t+1][repeat]=prev[repeat]
            pulses[-8:,t+1][reverse]=4095-prev[reverse]
        z=settings[j]
        z[:]=2*((pulses[...,None]>>np.arange(12))&1)-1
        z[0]=0
        z[1]=0
        z[1,7]=1
        # No sampled field of the instrument leaves the response calculation.
        draw=np.random.default_rng([816117,g,start+j])
        label=int(draw.integers(13))
        mode,lag=divmod(label-1,4)
        v=draw.integers(-8,9,12)
        scale=draw.uniform(.65,1.35)
        bias=draw.uniform(-240,240)
        direction=(-1)**int(draw.integers(2))
        noise=draw.normal(size=(32,8),scale=NOISE)
        a=(z*v).sum(-1)
        b=np.zeros_like(a)
        if label:
            b[:,lag+1:]=a[:,:-lag-1]
        intensity=a*a
        if label:
            intensity+=b*b
            if mode:
                intensity+=(2 if mode==2 else -2)*a*b
        answers[j]=direction*(bias+intensity*scale)+noise
    return settings,answers


def inputs(w):
    n=len(w)
    cells=w.reshape(n,-1,12)
    zeros=np.zeros_like(cells)
    later=[np.pad(w[:,:,:-d],((0,0),(0,0),(d,0),(0,0))).reshape(cells.shape) for d in (1,2,3,4)]
    # No memory, separate delayed energy, difference, sum.
    a=[cells]*5+[cells-q for q in later]+[cells+q for q in later]
    b=[zeros]+later+[zeros]*8
    return np.asarray(a,dtype='d').swapaxes(0,1),np.asarray(b,dtype='d').swapaxes(0,1)


def centered(x,axis):
    return x-x.mean(axis,keepdims=True)


def fit_axis(a,b,y):
    # Center away the unknown bias. Initialize with the leading weighted spectral direction.
    y0=y.reshape(len(y),1,-1)
    polarity=np.where(y0.mean(2)>=y0[:,:,:15].mean(2),1.,-1.)
    v=centered(y0,2)*polarity[...,None]
    h=np.zeros((*a.shape[:2],12,12))
    for op in (a,b):
        h+=op.swapaxes(2,3)@(op*(v[...,None]/v.shape[-1]))
    x=np.linalg.eigh(h)[1][...,-1:]*15
    penalty=np.full(x.shape[:2],.09)
    for _ in range(7):
        ax,bx=a@x,b@x
        residual=centered((ax*ax+bx*bx)[...,0],-1)-v
        jac=centered(2*(ax*a+bx*b),-2)
        transpose=jac.swapaxes(2,3)
        normal=transpose@jac
        damping=30+penalty*(normal.diagonal(axis1=2,axis2=3).sum(-1)/12)
        normal+=np.eye(12)*damping[...,None,None]
        rhs=transpose@residual[...,None]
        step=np.linalg.solve(normal,rhs)
        trial=np.minimum(10,np.maximum(-10,x-step))
        score=centered(((a@trial)**2+(b@trial)**2)[...,0],-1)-v
        improved=(score*score).sum(2)<(residual*residual).sum(2)
        x[improved]=trial[improved]
        penalty[improved]*=.4
        penalty[~improved]*=5
        penalty=np.clip(penalty,.0001,10.)
    return x[...,0]


def integer_candidates(z):
    # Nine discrete scales and both directions of every coordinate around
    # the least rounding displacement. Keep duplicates in their original positions.
    scales=np.linspace(.78,1.24,9)
    unrounded=z[:,:,None,:]*scales[:,None]
    grid=np.clip(np.rint(unrounded),-8,8)
    k=((grid-unrounded)**2).sum(3).argmin(2)
    i,j=np.indices(k.shape)
    origin=grid[i,j,k]
    plus=origin[:,:,None,:]+np.eye(12)
    minus=origin[:,:,None,:]-np.eye(12)
    return np.clip(np.concatenate([grid,plus,minus],2),-8,8)


def responses(op,candidates):
    z=candidates.swapaxes(-2,-1)
    x,r=op
    return np.square(x@z)+np.square(r@z)


def prefix(x,y):
    check(x.shape==(len(y),16,8,12) and y.shape==(len(y),16,8),'early only')
    ab=inputs(x)
    estimate=fit_axis(*ab,y)
    menu=integer_candidates(estimate)
    prediction=responses(ab,menu)
    intercept=prediction.mean(2)
    prediction-=intercept[:,:,None,:]
    dev=(prediction*prediction).sum(2)
    labels=y.reshape(len(y),-1)
    amplitude=centered(labels,1)
    # One-column regression after centering, retaining the candidate-specific intercept.
    cov=np.einsum('amtj,at->amj',prediction,amplitude)
    weight=cov/np.maximum(1e-10,dev)
    offset=labels.mean(1)[:,None,None]-intercept*weight
    residual=amplitude[:,None,:,None]-prediction*weight[:,:,None]
    normalized=(residual*residual).mean(2)/(NOISE*NOISE)
    loss=np.log1p(normalized)
    gap=np.abs(menu*np.sqrt(abs(weight))[...,None]-estimate[:,:,None,:])
    magnitude=np.abs(menu)
    signal=np.sqrt((amplitude**2).mean(1))[:,None,None]/640
    features=[
        loss,loss-loss.min((1,2),keepdims=True),loss-loss.min(2,keepdims=True),
        (abs(residual)/NOISE).mean(2),(abs(residual)<=NOISE).mean(2),
        abs(weight),abs(offset)/240,np.sqrt(dev/128)/640,intercept/640,
        magnitude.max(3)/8,(menu*menu).mean(3)/32,(menu==0).mean(3),(magnitude==8).mean(3),
        (gap*gap).mean(3),gap.max(3),(gap>.5).mean(3),np.broadcast_to(signal,loss.shape),
        np.ones_like(loss)]
    return menu,weight,offset,np.stack(features,3).clip(-10,10),normalized


def outcomes(x,y,menu,weight,offset):
    predicted=responses(inputs(x),menu)*weight[:,:,None,:]+offset[:,:,None,:]
    standardized=(predicted-y.reshape(len(y),1,-1,1))/NOISE
    return np.log1p((standardized**2).mean(axis=2))


def batch(x,y):
    menu,weight,offset,f,risk=prefix(x[:,:16],y[:,:16])
    credit=outcomes(x[:,16:],y[:,16:],menu,weight,offset)
    return f,credit,risk


def initial(g):
    r=np.random.default_rng([8448,g])
    theta=[r.normal(size=(18,32),scale=.15),np.zeros(32),r.normal(size=(32,1),scale=.03)]
    return [theta]+[[np.zeros_like(p) for p in theta] for _ in range(2)]


def rank_grad(features,target,theta):
    n=len(features)
    matrix=features.reshape(-1,18)
    w,b,v=theta
    active=np.tanh(matrix@w+b)
    diff=(active@v).reshape(n,-1)-target.reshape(n,-1)
    probabilities=np.exp(-4*features[...,1].reshape(n,-1))
    probabilities=.85*probabilities/probabilities.sum(1,keepdims=True)+.15/probabilities.shape[1]
    contrast=diff-(diff*probabilities).sum(1,keepdims=True)
    loss=float((contrast**2*probabilities).sum()/n)
    out=(2*contrast*probabilities/n).reshape(-1,1)
    hidden=(out@v.T)*(1-active**2)
    return loss,[matrix.T@hidden,hidden.sum(0),active.T@out]


def update(features,target,state,index):
    theta,m,v=state
    loss,grad=rank_grad(features,target,theta)
    for i,g in enumerate(grad):
        m[i]=.9*m[i]+.1*g
        v[i]=.999*v[i]+.001*g*g
        first=m[i]/(1-.9**index)
        second=v[i]/(1-.999**index)
        theta[i]-=.007*first/(np.sqrt(second)+1e-8)
    return loss


def decoded(s):
    return {mode:[[np.asarray(v,dtype='d') for v in block] for block in s[mode]]
            for mode in MODES}


def checkpoint(state):
    return {m:seal(*(v for b in state[m] for v in b)) for m in MODES}


def read_local(root,g,n,previous):
    path=root/str(g)/f'{n}.json'
    raw=path.read_bytes()
    d=json.loads(raw)
    check(canonical(d)==raw and d['n']==n and d['g']==g and d['prev']==previous,('chain',g,n))
    check(set(d['src'])==set(MODES) and len(d['logs'])==5,'local structure')
    if n==100:
        check(len(d['remember'])==5,'repeat entries')
        with np.load(path.parent/'first.npz',allow_pickle=False) as f:
            for j in range(0,100,BATCH):
                check(d['remember'][str(j)]==seal(f[f'x{j}'],f[f'y{j}']),'repeat archive')
    return d,sha256(raw).hexdigest()


def new_states(g):
    return {m:initial(g) for m in MODES}


def unroll(state,remember,j,data,record):
    f,t,risk=data
    check(f.shape==(20,13,33,18) and t.shape==risk.shape==f.shape[:-1],'counterfactual shape')
    check(seal(f,t,risk)==record['binding'],('counterfactuals',j))
    if j<100:
        remember[j]=(f,t)
    translated=t[(np.arange(BATCH)-1)%BATCH]
    costs=[]
    for m,features,goal in (('true',f,t),('shift',f,translated),('repeat',*remember[j%100])):
        fitted=record['mode'][m]
        loss=[update(features,goal,state[m],j//10+i) for i in (1,2)]
        check(loss==fitted['loss'],('optimizer loss',m,j,loss,fitted['loss']))
        check(seal(*state[m][0])==fitted['weights'],('parameter digest',m,j))
        costs.extend(loss)
    return dict(loss=costs,
                best_rows=int((t.reshape(20,-1).argmin(1)==risk.reshape(20,-1).argmin(1)).sum()),
                gap=float(t.min((1,2)).mean()),flat=int((f[...,7]==0).sum()),
                held_mean=float(t.mean()),ties=int((risk==risk.min((1,2),keepdims=True)).sum()-BATCH))


def validate_record(g,j,x,y,record):
    check(record['start']==j and record['tape']==seal(x,y),('paid',g,j))
    check(set(record['mode'])==set(MODES),'versions')
    for v in [record]+list(record['mode'].values()):
        c=v['cost']
        check(set(c)=={'cpu','wall','kib'} and c['kib']>0 and
              all(np.isfinite(q) and q>=0 for q in c.values()),'cost')
    for arm in record['mode'].values():
        check(len(arm['loss'])==2 and len(arm['weights'])==64,'optimizer steps')


def primary(g,local):
    previous=None
    state=new_states(g)
    remember={}
    checked=[]
    for n in range(100,1001,100):
        cp,previous=read_local(local,g,n,previous)
        for i,record in enumerate(cp['logs']):
            j=n-100+i*BATCH
            x,y=generate(g,j)
            validate_record(g,j,x,y,record)
            checked.append(unroll(state,remember,j,batch(x,y),record))
        if n==100:
            check(cp['remember']=={str(t):seal(*d) for t,d in remember.items()},'rehearsal')
        check(checkpoint(state)==checkpoint(decoded(cp['src'])),('all saved states',g,n))
    return dict(g=g,commitment=checkpoint(state),check=sha256(canonical(checked)).hexdigest())


def summary(g,local,primary_result,end,full=False):
    """Verify later blocks, continuing all checkpoints if requested."""
    check(primary_result['g']==g,'primary scope')
    remember={}
    with np.load(local/str(g)/'first.npz',allow_pickle=False) as f:
        for b in range(0,100,20):
            remember[b]=(f[f'x{b}'],f[f'y{b}'])
    ranks=[]
    signatures=[]
    generated=[]
    states=[]
    positions=[]
    prev=None
    previous=None
    state=None
    for n in range(100,end+1,100):
        cp,prev=read_local(local,g,n,prev)
        saved=decoded(cp['src'])
        stamps={m:seal(*saved[m][0]) for m in MODES}
        signatures.append(stamps)
        check(all(stamps[m]==cp['logs'][-1]['mode'][m]['weights'] for m in MODES),
              ('parameter metadata',g,n))
        selected=n>1000 and (full or n in (5000,10000))
        if selected and state is None:
            # For isolated continuation tests only, resume at the recorded optimizer state.
            state=previous
        for i,record in enumerate(cp['logs']):
            j=n-100+i*BATCH
            if n>1000:
                x,y=generate(g,j)
                validate_record(g,j,x,y,record)
                if selected:
                    ranks.append(unroll(state,remember,j,batch(x,y),record))
                    positions.append(j)
            generated.append(record)
        if n==1000:
            check(checkpoint(saved)==primary_result['commitment'],'primary continuation')
        if selected:
            signature=checkpoint(state)
            check(signature==checkpoint(saved),('extended optimizer',g,n))
            states.append(signature)
            if not full:
                state=None
        previous=saved
    return dict(g=g,primary=primary_result,
                continuation=dict(batches=len(positions),start=positions,
                    moments=sha256(canonical(states)).hexdigest(),
                    trace=sha256(canonical(ranks)).hexdigest()),
                paid=sha256(canonical([row['tape'] for row in generated])).hexdigest(),
                checkpoints=sha256(canonical(signatures)).hexdigest(),
                logs=semantic(generated))


def semantic(logs):
    result=[]
    for z in logs:
        calls={m:{k:z['mode'][m][k] for k in ('weights','loss')} for m in MODES}
        result.append([z['start'],z['tape'],z['binding'],calls])
    return sha256(canonical(result)).hexdigest()


def public(data,rows):
    import math
    with gzip.open(data/'practice.json.gz','rb') as f:
        buf=f.read()
        recorded=json.loads(buf)
    check(buf==canonical(recorded) and [d['g'] for d in recorded]==list(HISTORIES),'public membership')
    snapshots=[]
    tapes=[]
    all_batches=[]
    for expected,r in zip(recorded,rows,strict=True):
        g=r['g']
        logs=expected['log']
        check(expected['g']==g and len(logs)==500 and
              semantic(logs)==r['logs'],'public history')
        check(expected['bill']==bill(10000),'public price')
        check(set(expected['snapshots'])=={'0','100','1000','10000'},'stages')
        for n in (0,100,1000,10000):
            t=expected['snapshots'][str(n)]
            want={m:(seal(*initial(g)[0]) if n==0 else logs[n//20-1]['mode'][m]['weights'])
                  for m in MODES}
            check(t==want,'public snapshot')
            snapshots.append(t)
        tapes.extend(z['tape'] for z in logs)
        all_batches.extend(logs)
    check(len(tapes)==len(set(tapes))==4000,'repeated exposure block')
    charges={}
    for m in ('binding',*MODES):
        events=[(d if m=='binding' else d['mode'][m])['cost'] for d in all_batches]
        check(all(set(z)=={'cpu','wall','kib'} and z['kib']>0 and
                  all(np.isfinite(q) and q>=0 for q in z.values()) for z in events),'charge')
        charges[m]=dict(cpu=math.fsum(z['cpu'] for z in events),
                        peak_kib=max(z['kib'] for z in events),
                        summed_wall=math.fsum(z['wall'] for z in events))
    checked=400+sum(r['continuation']['batches'] for r in rows)
    check(checked==920,'targeted sample')
    return dict(histories=len(rows),all_batches=len(tapes),all_checkpoints=800,
                recomputed_bindings=checked,exposure=bill(80000),recorded_costs=charges,
                count=dict(ranked_updates_per_arm=checked*2,all_updates_per_arm=len(tapes)*2,
                           recomputed_proposals=checked*20*13*33,all_proposals=len(tapes)*20*13*33,
                           exposure_digest=sha256(canonical(tapes)).hexdigest(),
                           snapshot_digest=sha256(canonical(snapshots)).hexdigest()),
                by_group=[dict(g=v['g'],log=v['logs'],primary=v['primary']['check'],
                               continuation=v['continuation']['trace'],
                               end_moments=v['continuation']['moments'],
                               checkpoints=v['checkpoints'],extra_batches=v['continuation']['batches'])
                          for v in rows])


def bill(cases):
    n=32*cases
    return dict(resets=n,payloads=16*n,settings=96*n,requests=n,readings=8*n,moves=18*n)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local',type=Path,default=Path('work/.cache/intensity/practice'))
    parser.add_argument('--data',type=Path,default=Path('intensity'))
    args=parser.parse_args()
    rows=[]
    for g in HISTORIES:
        first=primary(g,args.local)
        rows.append(summary(g,args.local,first,10000,g==HISTORIES[0]))
    print(canonical(public(args.data,rows)).decode())


if __name__=='__main__':
    main()
