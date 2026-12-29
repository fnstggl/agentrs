"""Experiential learning comparison. One vote per task. No human labels."""
import numpy as np
from belief import Session, Memory, prior, fit, norm, catalogue
import sqlworld, foreign
import json, time, sys, sqlite3
from pathlib import Path

def panels(seed,n,mode='practice'):
    """A controller with a hidden output alphabet, fresh wiring and drift.
    During practice a key can turn on, combine two buttons, or read a latch.
    Testing uses previously absent count thresholds and inhibiting circuits.
    """
    r=np.random.default_rng(seed)
    x=r.random((n,256)).argsort(1)[:,:32]
    x=(2*((x[:,:,None]>>np.arange(8))&1)-1).astype('f')
    states=[]
    for _ in range(2):
        u=np.take_along_axis(x,r.random((n,1,8)).argsort(2),axis=2)*r.choice([-1,1],(n,1,8))
        a,b,c,d=(u[:,:,:4]>0).transpose(2,0,1)
        if mode=='practice':
            on=np.where(r.random((n,1))<.5,a,a & b)
            on=np.where(r.random((n,1))<.26,np.where(a,b,c),on)
        elif mode=='absent':
            on=np.where(r.random((n,1))<.5,(a & b)|(c & (a|b)),(a | b)&c)
        elif mode=='parity':
            on=a ^ b ^ c
        elif mode=='noise':
            on=r.random(a.shape)<.5
        states.append(on.astype(int))
    code=r.random((n,4)).argsort(1)
    y=np.take_along_axis(code,states[0]+2*states[1],1)
    return x,y

def generate(label,seed,n):
    if label=='sqlite': return sqlworld.make(seed,n)
    if label=='relay': return foreign.make(seed,n)
    return panels(seed,n,label)

def scores(p,y):
    p=norm(p.clip(1e-10))
    log=-np.log(p[np.arange(len(y)),y]).mean()
    best=p>=p.max(1,keepdims=True)-1e-5
    hit=norm(best.astype(float))[np.arange(len(y)),y].mean()
    return [float(log),float(hit)]

def play(x,y,w,method='active',limit=8,trace=False):
    """First 20 randomly ordered rows eligible. Last 12 always private.
    The policy knows query descriptors. Gives feedback via see() alone.
    """
    s=Session(x,w)
    t=np.arange(20,32)
    out=[]
    events=[]
    for j in range(limit+1):
        p=s.forecast()
        out.append(scores(p[t],y[t]))
        if j==limit: break
        a=np.array([i for i in range(20) if i not in s.used])
        if method in ('active','scramble','fixed'):
            v=s.utility(a,t)
            choice=int(a[np.argmax(v)])
        elif method=='entropy':
            v=(-p[a]*np.log(p[a])).sum(1)
            choice=int(a[np.argmax(v)])
        elif method=='random': choice=int(a[0]); v=np.zeros(1)
        else: raise ValueError(method)
        if trace: events.append(dict(probe=choice,forecast=p[choice].tolist(),gain=float(v.max()),
                                observed=int(y[choice]),partition_mass=s.state()[1].tolist()))
        s.see(choice,int(y[choice]))
    if trace: return events,out
    return out

def kernel(x,y,limit=8):
    """Bayesian model averaging over length scales, ridge and calibration.
    Marginal scores use only predictions made before each label is revealed."""
    X=np.where(x>0,1.,-1.)
    D=X@X.T/8
    K=np.stack([np.ones_like(D),.2+D,.2+D+D**2,*[np.exp((D-1)*t) for t in (.6,2.,5.)]])
    K=K.repeat(2,0)
    K+=np.eye(len(x))*np.tile([.04,.5],6)[:,None,None]
    tau=np.array([1.,2.,4.,8.])[None,:,None,None]
    out=[]
    logp=np.zeros((len(K),4))
    for j in range(limit+1):
        if j:
            A=np.linalg.solve(K[:,:j,:j],np.broadcast_to(np.eye(4)[y[:j]]-.25,(len(K),j,4)))
            z=(K[:,j:,:j]@A)[:,None]*tau
        else: z=np.zeros((len(K),4,len(x),4))
        p=norm(np.exp(z-z.max(-1,keepdims=True)))
        v=norm(np.exp(.7*(logp-logp.max())).ravel()).reshape(logp.shape)
        out.append(scores(np.einsum('ab,abij->ij',v,p[:,:,-12:]),y[-12:]))
        if j<limit: logp+=np.log(p[:,:,0,y[j]].clip(1e-10))
    return out

def train(seed,mode):
    x,y=generate(mode,seed,256)
    methods={}
    for n in [4,32,256]:
        methods['p'+str(n)]=fit(x[:n],y[:n],16,passes=2).weights()
    rng=np.random.default_rng(seed+333)
    methods['shuffled']=fit(x[:,:16],rng.permuted(y[:,:16],axis=1),16,passes=2).weights()
    methods['size']=fit(x,y,16,level='size',passes=2).weights()
    return methods

def run(seed,n=48,dev=False):
    start=time.process_time()
    a=train(seed,'practice')
    b=train(seed+300000,'sqlite')
    rec={'seed':seed,'sqlite':sqlite3.sqlite_version,'n':n,'cpu_fit':time.process_time()-start,'sets':{}}
    for i,domain in enumerate(['practice','absent','sqlite','relay','parity','noise']):
        x,y=generate(domain,seed+1000000+10000*i,n)
        arms={'cold':(prior(),'active'),'cold_random':(prior(),'random'),
              'synthetic':(a['p256'],'active'),'syn_random':(a['p256'],'random')}
        if domain in ('sqlite','practice','absent'):
            src=b if domain=='sqlite' else a
            arms.update({k:(src[k],'active') for k in ('p4','p32','size','shuffled')})
            arms['entropy']=(src['p256'],'entropy')
            if domain=='sqlite':
                arms['database']=(src['p256'],'active')
                arms['db_random']=(src['p256'],'random')
        if domain=='noise': arms={'cold':arms['cold'],'synthetic':arms['synthetic']}
        z=rec['sets'][domain]={}
        for arm in ['kernel',*arms]:
            t0=time.process_time()
            ab=np.array([kernel(xx,yy) if arm=='kernel' else play(xx,yy,*arms[arm]) for xx,yy in zip(x,y)])
            z[arm]={'nll':ab[:,:,0].mean(0).round(7).tolist(),'accuracy':ab[:,:,1].mean(0).round(7).tolist(),
                    'cpu':time.process_time()-t0,'last':ab[:,-1,0].round(6).tolist()}
        print(domain, {k:round(v['nll'][-1],4) for k,v in z.items()}, round(time.process_time()-start,1),flush=True)
    rec['cpu']=time.process_time()-start
    return rec

if __name__=='__main__':
    seed=int(sys.argv[1])
    rec=run(seed,int(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(rec,indent=1)+'\n')
