"""Do previous tasks teach the learner *how* its operations change?"""
import sys,time,json
import numpy as np
import torch
from stop_traces import learned_bank,r,host,A
from probe_study import task,law,switched
from swm2.v3gpu import edit_basis as E
from summarize import paired


def generator(seed,i):
    # Recreate the private world used by the original anonymous practice.
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    a,b,c=rng.uniform(.82,1.18,3)
    slope,shift=rng.uniform(.3,.65),rng.uniform(-.15,.15)
    theta,dist=np.arctan(slope),-shift/np.hypot(1.,slope)
    def make(delta):
        t=theta+delta[1]
        return lambda x,y:np.where(np.cos(t)*x+np.sin(t)*y+dist+delta[0]>0,
                                     np.tanh(a*x+b*y),np.tanh(c*x-y))
    return f,make


def history(seed,create,v,op,replay=False):
    mem=E.Memory(torch.zeros(24))
    saved=[]
    for j in range(16):
        if replay:
            j%=4
        rng=np.random.default_rng(seed+1000+j)
        value=rng.uniform(.12,.48)*rng.choice([-1,1])
        x,y,_=task(seed+1500+j,create(v*value),4,2,48)
        mem=E.teach(mem,op,x,y)
        saved.append(mem)
    return saved


def problem(seed,f,g,j):
    rng=np.random.default_rng(seed)
    x=rng.uniform(-1,1,(152,5))
    a,b,c,d=x[:,rng.choice(5,4,replace=False)].T
    if j%2==0:
        y=f(g(a,b),g(c,d))
    else:
        y=g(f(a,b),f(c,d))
    y=y*rng.choice([-1,1])*rng.uniform(.7,1.4)+rng.uniform(-.5,.5)+rng.normal(0,.03,len(x))
    return torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)


def loss(p,h,x,y):
    pred=r.E.deploy(p,h,None,None,x[56:])
    return round(float((pred-y[56:]).square().mean()),8)


def ask(bank,tweak,x,y,n,ids):
    idx=[*range(8),*[8+j for j in ids[:n-8]]]
    h=A.Host(x[idx],y[idx],x[:0],None)
    p,tr,s=r.E.research_episode(bank,h,0,None,policy=E.policy(bank,tweak))
    assert not tr and s['fits']==8800*len(tweak)
    return loss(p,h,x,y),p,s['fits']


def key(p):
    return [p.tree, [q.sign for q in p.ops], p.ops[1].op.weights[0,:3].tolist()]


def run(i):
    seed=2143000+i*3000
    start=time.process_time()
    f,create=generator(seed,i)
    f0,g0,bank=learned_bank(seed,i)
    t=time.process_time()
    rng=np.random.default_rng(seed+1800)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    u=np.array([-v[1],v[0]])
    main=history(seed,create,v,bank[1])
    wrong=history(seed,create,u,bank[1])
    replay=history(seed,create,v,bank[1],True)
    torch.testing.assert_close(replay[3].score,main[3].score,atol=0,rtol=0)
    new=main[-1].direction()
    angles={'history':E.along(new),'four':E.along(main[3].direction()),'replay':E.along(replay[-1].direction()),
            'wrong':E.along(wrong[-1].direction()),'isotropic':E.universal(),
            'offset':E.along(torch.tensor([1.,0.])), 'frozen':torch.zeros(1,2)}
    elapsed=time.process_time()-t
    rows=[]
    # Two matched and two counterfactual recipients reuse their inputs and noise.
    for j in range(2):
        move=v*rng.choice([-1,1])*rng.uniform(.12,.48)
        for mode,direction in [('related',move),('changed',u*(move@v))]:
            x,y=problem(seed+2200+j,f,create(direction),j)
            tic=time.process_time()
            h=host(x,y)
            p,tr,s=r.E.research_episode(bank,h,24,None,policy=E.policy(bank,angles['history']))
            ids=[q['row'] for q in tr]
            assert len(ids)==len(set(ids))==24 and len(h.y)==32
            val=loss(p,h,x,y)
            live_cpu=time.process_time()-tic
            score={}
            count=s['fits']
            for k,delta in angles.items():
                score[k]=[]
                for n in (8,32):
                    err,art,billed=ask(bank,delta,x,y,n,ids)
                    count+=billed
                    score[k].append(err)
                if k=='history':
                    assert val==err and key(p)==key(art)
            # Equally active, same number of proposed perturbations.
            control=host(x,y)
            alt,other,report=r.E.research_episode(bank,control,24,None,policy=E.policy(bank,angles['isotropic']))
            assert len(other)==len(ids)
            rows.append(dict(mode=mode,j=j,score=score,live=val,reference=loss(alt,control,x,y),
                trace=[[q['row'],round(q['forecast'],6),round(q['alternative'],6),round(q['error'],6)] for q in tr],
                other=[q['row'] for q in other],fits=count+report['fits'],live_fits=s['fits'],live_cpu=live_cpu,
                first=key(tr[0]['before']),final=key(p)))
    return dict(i=i,seed=seed,cpu=time.process_time()-start,practice=t-start,teaching=elapsed,
                direction=new.tolist(),foil=wrong[-1].direction().tolist(),rows=rows)


def analyze(data):
    assert [b['i'] for b in data]==list(range(12))
    out={k:sum(b[k] for b in data) for k in ('cpu','practice','teaching')}
    for mode in ['related','changed']:
        rows=[[q for q in b['rows'] if q['mode']==mode] for b in data]
        tab=lambda f:np.array([[f(q) for q in block] for block in rows])
        L=tab(lambda q:q['live'])
        z=out[mode]=dict(live=float(L.mean()),fits=int(tab(lambda q:q['fits']).sum()),
            live_fits=int(tab(lambda q:q['live_fits']).sum()),timed_live=float(tab(lambda q:q['live_cpu']).sum()))
        def diff(loss):
            v=(loss-L).mean(1)
            return dict(mse=float(loss.mean()),interval=paired(v),wins=int(sum(v>0)),
                        leave_best_out=float((sum(v)-max(v))/(len(v)-1)))
        z['independent_active']=diff(tab(lambda q:q['reference']))
        for k in rows[0][0]['score']:
            A=tab(lambda q:q['score'][k])
            z[k]=dict(**diff(A[:,:,1]),initial=float(A[:,:,0].mean()),
                      gained=paired((A[:,:,0]-A[:,:,1]).mean(1)))
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        data=[json.loads(x) for p in sys.argv[2:] for x in open(p)]
        print(json.dumps(analyze(data),indent=2,allow_nan=False))
    else:
        for j in map(int,sys.argv[1:]):
            print(json.dumps(run(j),separators=(',',':'),allow_nan=False),flush=True)
