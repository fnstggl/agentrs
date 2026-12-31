"""Rebuild proposal measurements, updates and intervention ranks."""
import ctypes as ct
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import time
import numpy as np

MODES=('live','repeat','scramble','blind')
ARCS={m:np.array(list(product(*[(0,i+2,i+3) if i<m-1 else (0,i+2)
                                 for i in range(m)])),np.int32) for m in (2,3)}


def check(ok,what):
    if not ok:
        raise ValueError(what)


def digest(data):
    if isinstance(data,np.ndarray):
        data=data.tobytes()
    if not isinstance(data,bytes):
        data=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return sha256(data).hexdigest()


def archive(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def native(path):
    lib=ct.CDLL(str(Path(path).resolve()))
    i,p=ct.c_int,ct.c_void_p
    lib.reconstruct.argtypes=[i]*4+[p]*4
    lib.reconstruct.restype=i
    lib.value.argtypes=[i]+[p]*5
    lib.value.restype=None
    return lib


def bank(lib,x,y,width):
    a,b=[np.ascontiguousarray(v,np.int32) for v in (x,y)]
    check(a.ndim==3 and a.shape==b.shape and a.shape[-1]==12,'prefix')
    out=np.empty((len(a),len(ARCS[width]),33))
    tie=lib.reconstruct(width,len(ARCS[width]),len(a),a.shape[1],
                         *[u.ctypes.data for u in (ARCS[width],a,b,out)])
    check(tie>=0 and np.isfinite(out).all(),'fit')
    return out,(tie%65536,tie//65536)


def feedback(lib,x,y,offers):
    check(x.shape==y.shape==(len(x),8,12) and offers.shape==(len(x),6,33),'credit input')
    check(x.dtype==y.dtype==np.int32 and offers.dtype==np.float64 and
          all(v.flags.c_contiguous for v in (x,y,offers)) and
          np.all((x>=0)&(x<28)) and np.all(abs(y)==1),'credit type')
    out=np.empty((len(x),6))
    lib.value(len(x),*[v.ctypes.data for v in (ARCS[2],x,y,offers,out)])
    return out


def rollout(rng,x,coeff,reads):
    u=rng.random(x.shape)
    y=np.empty_like(x)
    # Keep an effective signed queue, condition on the visible request.
    batch=np.arange(len(x))[:,None]
    mem=np.zeros((3,*x.shape[:2]),int)
    routes=reads[:,:,None]
    for i in range(12):
        token=x[:,:,i]
        d=1-2*(token%2==0).astype(int)
        accepted=u[:,:,i] < .5+(mem[1]+mem[1]+mem[2])*d/20
        y[:,:,i]=accepted*2-1
        new=d*coeff[batch,token//2]
        failed=np.take_along_axis(mem,routes,axis=0)
        older=np.where(accepted,mem[1],failed[1])
        mem[1]=np.where(accepted,new,failed[0])
        mem[2]=older
    return y


def build(lib,h,j):
    rng=np.random.default_rng([310038,h,j])
    n=16<<int(rng.integers(2))
    kind=rng.integers(3,size=100)
    gains=rng.choice((-2,-1,1,2),size=(100,14))
    gains[:,:2]=[0,2]
    coeff=gains*rng.choice((-1,1),size=(100,1))
    r=np.stack((rng.integers(3,size=100),2*rng.integers(2,size=100)))
    shape=(100,n,12)
    x=rng.integers(28,size=shape)
    covered=2*(rng.random((100,n,13)).argsort(axis=-1)[:,:,:12]+1)+rng.integers(2,size=shape)
    for i in range(2,n):
        x[kind==1,i]=covered[kind==1,i]
        x[kind==2,i]=3+2*((i-2)%13)
    x[:,:2]=np.array([1,0])[None,:,None]
    x=x.astype(np.int32)
    y=rollout(rng,x,coeff,r)
    offers,ties=bank(lib,x,y,2)
    seal=digest(offers)
    u=rng.integers(28,size=(100,8,12)).astype(np.int32)
    v=rollout(rng,u,coeff,r)
    targets=feedback(lib,u,v,offers)
    stats=dict(block=j,installations=100,orders=100*(n+8),moves=1400*(n+8),
               replies=1200*(n+8),observations=digest(x.tobytes()+y.tobytes()),
               feedback=digest(u.tobytes()+v.tobytes()),frozen=seal,credit=digest(targets))
    check(seal==digest(offers),'bank changed')
    z=offers[:,:,14:32].copy()
    raw=np.dstack([z,targets]).astype('<f8')
    stats['data']=digest(raw)
    return z,targets,raw,stats,kind,(r[0]*2+r[1]//2),ties


def initial(h):
    state=np.zeros((4,3,38,64))
    base=np.random.default_rng([209816,h]).standard_normal((38,64))
    state[:,0]=base*np.array([.15]*36+[.05,.02])[:,None]
    return state


def inputs(z,blind=False):
    offset=(0,0,0,1,3,1,.4,1,.5,0,0,.5,.4,24,.5,.5,.5,.5)
    gain=(20,16,16,.6,.2,.6,2,.45,1,.5,20,2,2,.05,1,1,1,1)
    a=(z-offset)*gain
    if blind:
        a[...,:13]=0
    return np.concatenate((a,a-a.mean(axis=-2,keepdims=True)),axis=-1)


def centered(y):
    return y-y.mean(axis=-1,keepdims=True)


def forecast(w,f):
    hid=np.tanh(np.matmul(f,w[:36])+w[36])
    return centered(np.matmul(hid,w[-1]))/40.


def derivative(w,f,rewards):
    units=np.tanh(np.matmul(f,w[:36])+w[-2])
    residual=centered(units@w[-1])-40*centered(rewards)
    val=float(np.square(residual).mean()/2)
    seed=centered(residual).ravel()/residual.size
    flat=units.reshape(-1,64)
    delta=(1.-flat**2)*seed[:,None]*w[-1]
    d=np.vstack((np.matmul(f.reshape(-1,36).T,delta),delta.sum(axis=0),
                 np.matmul(seed,flat)))
    return val,d


def train_step(state,f,y,block):
    w,ema,second=state
    errors=[]
    for i in range(10):
        step=10*block+i+1
        key=slice(10*i,10*(i+1))
        val,d=derivative(w,f[key],y[key])
        errors.append(val)
        ema[:]=.9*ema+.1*d
        second[:]=.999*second+.001*d*d
        w[:]-=.002*(ema/(1-.9**step))/(np.sqrt(second/(1.-.999**step))+1e-8)
    total=0.
    for item in errors:
        total+=item
    return total/10


def cycle(h,j,state,z,y,first):
    records={}
    for i,mode in enumerate(MODES):
        params=state[i,0]
        before=digest(params)
        f=inputs(z,mode=='blind')
        pred=forecast(params,f)
        ids=np.argmax(pred,axis=1)
        d=pred-centered(y)
        log=dict(before=before,forecast=digest(pred),chosen=list(map(int,ids)),
                 observed=list(map(float,y[np.arange(100),ids])),
                 mean=float(np.mean(y)),max_mean=float(np.max(y,axis=1).mean()),
                 held_mse=float(np.mean(d*d)))
        target=y
        if mode=='repeat':
            f,target=inputs(first[0]),first[1]
        if mode=='scramble':
            order=np.random.default_rng([631822,h,j]).random(y.shape).argsort(axis=1)
            target=y[np.arange(len(order))[:,None],order]
        log['loss']=train_step(state[i],f,target,j)
        log['after']=digest(params)
        records[mode]=log
    return records


def replay_block(h,j,s,state,z,y,first,stats):
    check(s['experience']==stats['data'],'training experience')
    check(stats=={k:v for k,v in s['stats'].items() if k!='times'},'training inputs')
    check(set(s['stats']['times'])=={'first','proposal','read','score'},'cost coverage')
    check(s['old']==digest(state),'starting state')
    expected=cycle(h,j,state,z,y,first)
    for m,v in expected.items():
        bad=[k for k,val in v.items() if val!=s['report'][m][k]]
        check(not bad,(h,j,m,bad))
    check(s['new']==digest(state),'result state')
    return expected


def cost(meter,log):
    check(set(meter)=={'cpu','wall','kib'} and all(np.isfinite(t) and t>=0 for t in meter.values()),
          'meter')
    log['cpu']+=meter['cpu']
    log['wall']+=meter['wall']
    log['max_kib']=max(log['max_kib'],meter['kib'])


def gradient_test(w,a,y):
    # Compare the entire derivative to directional perturbations. No fitting.
    r=np.random.default_rng(13494211)
    _,grad=derivative(w,a,y)
    def objective(theta):
        q=np.einsum('...i,ih->...h',a,theta[:36])
        q=np.tanh(q+theta[36])
        p=np.sum(q*theta[37],axis=-1)-40*y
        return ((p-p.mean(axis=-1,keepdims=True))**2).mean()/2
    err=[]
    for _ in range(4):
        d=r.normal(size=w.shape)
        d/=np.linalg.norm(d)
        step=1e-5
        approx=(objective(w+step*d)-objective(w-step*d))/(2*step)
        err.append(float(abs(approx-(grad*d).sum())))
    check(max(err)<1.e-8,'projection derivative')
    return max(err)


def run_training(root,lib,cache=None):
    raw=archive(root/'practice.json.gz')
    check([v['history'] for v in raw]==list(range(8)),'practice histories')
    counts=Counter()
    costlog=Counter()
    totals=Counter()
    snapshots={}
    history=[]
    probes=[]
    for h,unit in enumerate(raw):
        logs=unit['logs']
        check(len(logs)==100 and set(unit)=={'history','logs'},'training units')
        state=initial(h)
        snapshots[h,0]=state[:,0].copy()
        relative=Counter()
        for j,item in enumerate(logs):
            z,y,packed,stats,k,w,(near,revised)=build(lib,h,j)
            if not j:
                first=z.copy(),y.copy()
            if j in (0,99):
                probes.append(gradient_test(state[0,0],inputs(z[:10]),y[:10]))
            predicted=replay_block(h,j,item,state,z,y,first,stats)
            for v in (*item['stats']['times'].values(),item['update']):
                cost(v,costlog)
            if cache:
                c=cache/str(h)
                check((c/f'{j}.state').read_bytes()==state.tobytes(),'optimizer checkpoint')
                check(json.loads((c/f'{j}.data').read_bytes())==item['stats'],'raw statistics')
                check(json.loads((c/f'{j}.json').read_bytes())==item,'log')
                b=c/(f'{j}.bin' if j else 'first.bin')
                check(b.read_bytes()==packed.tobytes(),'checkpoint measurements')
            for key in ('orders','moves','replies','installations'):
                counts[key]+=stats[key]
            counts['blocks']+=1
            counts['steps']+=40
            counts['near_half_systems']+=near
            counts['changed_rounding_systems']+=revised
            counts['flat_credit']+=int((np.ptp(y,axis=1)==0).sum())
            counts['prefix_'+str(stats['orders']//100-8)]+=100
            for name,a in (('rule',w),('schedule',k)):
                counts.update(name+'_'+str(i) for i in a)
            if j in (0,9,99):
                snapshots[h,j+1]=state[:,0].copy()
            if j>=90:
                experience=centered(y)
                for m in MODES:
                    picked=predicted[m]['chosen']
                    delta=experience[np.arange(100),picked]
                    totals[m]+=float(delta.sum())
                    relative[m]+=float(delta.mean())/10
                    counts['correct_rule_'+m]+=int((picked==w).sum())
                    counts['pick_agreement_'+m]+=int(np.equal(picked,predicted['live']['chosen']).sum())
                totals['best_observed']+=float(experience.max(1).sum())
        history.append(dict(h=h,final_state=digest(state),last_1000=relative))
    counts['fields']=2*counts['replies']
    counts['systems']=counts['installations']*6*3
    counts['forecast_ticks']=counts['installations']*6*96
    result=dict(counts=counts,practice_meter=costlog,last_1000_mean={k:v/8000 for k,v in totals.items()},
                history=history,max_gradient_error=max(probes),practice_sha=digest(raw))
    return snapshots,result

POLICIES={'live':(100,0),'identity':(100,0),'initial':(0,0),
          'n100':(1,0),'n1000':(10,0),'repeated':(100,1),
          'scramble':(100,2),'blind':(100,3)}
METHODS=(*POLICIES,'draw','in_sample','halves','hold','paired')
BUYERS=('plain','repeat','cover','active','corrected')
KINDS=('Keep','Flip','Stripe','Hold','Undo')


def directions(x,y):
    # Signed request design. The load zero is removed before fitting.
    m=len(x)
    out=np.zeros((18,m,12,13),np.int16)
    slot=np.zeros((18,m,5),int)
    h=np.arange(18)[:,None]
    case=np.arange(m)
    for j in range(12):
        token=x[:,j]
        d=(token%2)*2-1
        for r,c in enumerate((2,1,1),2):
            v=slot[:,:,r]
            out[h,case,j,np.maximum(abs(v)-1,0)]+=c*np.sign(v)*d
        slot[:,:,1]=d*(token//2)
        denied=np.take_along_axis(slot,ARCS[3][:,None,:],axis=2)
        slot[:,:,2:]=np.where(y[None,:,j,None]==1,slot[:,:,1:4],denied)
    return out.reshape(18,-1,13)


def exact_rounded(gram,rhs):
    # Fraction-free elimination of the integer system plus exact back solve.
    from fractions import Fraction as F
    a=np.column_stack((gram,rhs)).tolist()
    n=len(a)
    prev=1
    for i,row in enumerate(a):
        for b in a[i+1:]:
            for k in range(i+1,n+1):
                b[k]=(b[k]*row[i]-row[k]*b[i])//prev
        prev=row[i]
    sol=[F(0)]*n
    for j in range(n-1,-1,-1):
        sol[j]=(a[j][-1]-sum(a[j][i]*sol[i] for i in range(j+1,n)))/F(a[j][j])
    return [min(2,int(abs(q)+F(1,2)))*(1 if q>=0 else -1) for q in sol]


def independent_levels(matrix,y,stats):
    m=matrix.astype(np.int64)
    trans=m.swapaxes(1,2)
    gram=(trans@m)+np.diag([25]+[40]*12)
    rhs=10*(trans@y.ravel()[:,None])
    val=np.linalg.solve(gram,rhs)[...,0]
    result=np.clip(np.sign(val)*np.floor(abs(val)+.5),-2,2).astype(int)
    for k in np.flatnonzero(np.min(np.abs((abs(val)%1)-.5),axis=1)<1e-8):
        result[k]=exact_rounded(gram[k],rhs[k,:,0])
        stats['rational_boundary_checks']+=1
    return result


def structural_odds(x,y,rows,stats):
    import math
    mat=directions(x,y)
    exact=independent_levels(mat,y,stats)
    different=(exact!=rows[:,1:14]).any(1)
    stats['changed_by_exact_rounding']+=int(different.sum())
    hats=(rows[:,1:14].astype(int)[:,None,:]*mat).sum(-1)
    products=[]
    for z,h in zip(hats*y.ravel()[None,:],rows[:,32]):
        p=math.prod((10+z).tolist())
        m=math.prod((10-z).tolist())
        stats['integer_sign_ties']+=int(p==m)
        stats['float_sign_mismatch']+=int((1 if p>=m else -1)!=h)
        products.append(max(p,m))
    return max(products),different


def control(x,y):
    # A type-specific sign reversal and both orientations.
    import math
    f=(x%2*2-1)*y
    corr=[int(abs(f.sum()))]
    for j in range(1,14):
        corr.append(int(abs((f*np.where(x//2==j,-1,1)).sum())))
    j=corr.index(max(corr))
    good=(f.size+corr[j])//2
    wrong=f.size-good
    ll=(good*math.log(1.5)+wrong*math.log(.5))/f.size
    return j,ll,15**good*5**wrong


def vote(method,rows,snapshots,h,n):
    theta=None
    z=rows[:,14:32]
    if method in POLICIES:
        j,b=POLICIES[method]
        theta=snapshots[h,j][b]
        scores=forecast(theta,inputs(z,method=='blind'))
    elif method=='draw':
        scores=np.random.default_rng([129074,n]).uniform(size=18)
    elif method in ('halves','in_sample'):
        scores=z[:,1 if method=='halves' else 0]
    else:
        scores=np.full(18,-10.)
        for i,row in enumerate(ARCS[3].tolist()):
            if row==[2,3,4] or (row==[3,4,0] and method=='paired'):
                scores[i]=z[i,0]
    return scores,None if theta is None else digest(theta)


def program(spec):
    # Expected D01 bytes for the two fixed lowerings.
    key,g,w,m=spec
    values=[5*(-1 if key and k==key else 1) for k in range(14)] if key>=0 else g
    table=[s*v for v in values for s in (-1,1)]+[0,0]
    nodes=[['input'],['constant',0],['constant',1],['gather',0,table]]
    init=[]
    output=3
    if key<0:
        init=[0]*4
        nodes.extend([['write',0,3]]+[['read',j] for j in range(4)]+[
            ['constant',29],['compare',0,9],['constant',28],['compare',0,11],
            ['affine',6,2,0]])
        src=[1,5,6,7,8]
        total=1
        for i in range(3):
            a=len(nodes)
            nodes.extend([['combine',total,13 if not i else 6+i],
                          ['select',12,src[w[0][i]],6+i],
                          ['select',10,src[w[1][i]],a+1],['write',i+1,a+2]])
            total=a
        nodes.extend([['gather',0,[0,1]*15],['compare',26,2],
                      ['affine',total,-1,0],['select',27,total,28]])
        output=29
    raw=json.dumps(dict(initial=init,nodes=nodes,out=output),sort_keys=True,separators=(',',':'))
    return dict(spec=spec,raw=raw,sha=digest(raw.encode()),bytes=len(raw),nodes=len(nodes),
                cells=len(init),charge=len(nodes)+sum(len(t[2]) for t in nodes if t[0]=='gather'))


def check_arm(entry,rows,selector,reference,bypass,prefix,ctrl,base,method):
    r=entry['work']
    i=int(np.argmax(selector))
    check(r['bank']==digest(rows) and r['prior']==reference,'selector seals')
    check(selector.tolist()==r['scores'] and r['index']==i,('rank',method))
    check(r['control']==ctrl and r['bypass']==bypass and abs(r['baseline']-base)<2.e-13,
          'admission')
    expected=([ctrl,[],[],[]] if bypass else
              [-1,rows[i,:14].astype(int).tolist(),[ARCS[3][i].tolist(),[1,2,3]],[2,1,1]])
    check(entry['prefix']==prefix,'arm prefix')
    check(all(entry[k]==v for k,v in program(expected).items()),'selected bytes')
    return i


def deploy(root,lib,snapshots):
    aggregate=Counter()
    charges=Counter()
    same=Counter()
    odds=Counter()
    bypass_count=Counter()
    recover=Counter()
    sensitive=[]
    for buyer in BUYERS:
        inputs_list=archive(root/f'buy-{buyer}.json.gz')
        locks=archive(root/f'learned-{buyer}.json.gz')
        check([(t['g'],t['k']) for t in inputs_list]==list(product(range(963200,963208),KINDS)),
              'development cases')
        for tape,row in zip(inputs_list,locks,strict=True):
            g=tape['g']
            h=g-963200
            label=tape['k']
            structural=label in ('Hold','Undo')
            X,Y=tape['x'],tape['y']
            check(len(X)==len(Y)==32 and X[:2]==[[1]*12,[0]*12],'history')
            check(all(tape[k]==row[k] for k in ('g','k','sha')) and row['sha']==digest([X,Y]),
                  'source')
            check(set(row['arms'])=={name+s for name in METHODS for s in ('','-cold')},
                  'method census')
            for n,suffix in [(16,''),(32,'-cold')]:
                packed,(near,rev)=bank(lib,[X[:n]],[Y[:n]],3)
                rows=packed[0]
                check(rows.tolist()==row['banks'][str(n)],'full candidate bank')
                prefix=digest([X[:n],Y[:n]])
                a,b=np.asarray(X[:n]),np.asarray(Y[:n])
                j,base,best=control(a,b)
                maximum,changed=structural_odds(a,b,rows,odds)
                admit=base>max(rows[:,14])
                check(admit==(best>maximum),'admission versus integer product')
                aggregate.update(prefixes=1,candidates=18,near_half_systems=near,
                                 changed_rounding_systems=rev,integer_admission_ties=int(best==maximum))
                if admit:
                    bypass_count[label]+=1
                decisions={}
                for m in METHODS:
                    record=row['arms'][m+suffix]
                    score,prior=vote(m,rows,snapshots,h,n)
                    idx=check_arm(record,rows,score,prior,admit,prefix,j,base,m)
                    cost(record['cost'],charges)
                    aggregate.update(deployments=1,scored=18,
                                     rank_ties=int(np.sum(score==score[idx])>1),
                                     changed_selected_gains=int(not admit and changed[idx]))
                    if changed[idx] and not admit:
                        sensitive.append([buyer,g,label,n,m,idx])
                    decisions[m]=idx
                if structural:
                    for m,v in decisions.items():
                        same[m]+=int(v==decisions['live'])
                        correct=[2,3,4] if label=='Hold' else [3,4,0]
                        recover[m]+=int(not admit and ARCS[3][v].tolist()==correct)
                check(row['arms']['live'+suffix]['raw']==row['arms']['identity'+suffix]['raw'],
                      'identity')
    return dict(total=aggregate,fit_cost=charges,exact=odds,bypass=bypass_count,
                structural_live_pick_matches=same,structural_rule_matches=recover,selected_at_boundary=sensitive)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('shared')
    p.add_argument('--root',type=Path,default=Path('backlog'))
    p.add_argument('--cache',type=Path)
    args=p.parse_args()
    lib=native(args.shared)
    t=time.process_time()
    snaps,history=run_training(args.root,lib,args.cache)
    a=time.process_time()
    final=deploy(args.root,lib,snaps)
    print(json.dumps(dict(training=history,selection=final),sort_keys=True,separators=(',',':')))
    print('CPU seconds for training and selection',a-t,time.process_time()-a,file=sys.stderr)
