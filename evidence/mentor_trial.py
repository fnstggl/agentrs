"""Frozen teacher, successor teacher and fresh purchase policy."""
import hashlib
from inquiry_panel import *
from swm2.v3gpu import mentor as M
from swm2.v3gpu import selfteach as S


def archive(path,i):
    data=torch.load(Path(path)/f'practice_{i}.pt',weights_only=True)
    pad=torch.nn.utils.rnn.pad_sequence
    losses=[((y-y.min())/(.01+y.mean())).clamp(max=4) for _,y in data]
    return (pad([x for x,_ in data],batch_first=True),pad(losses,batch_first=True,padding_value=-1))


def digest(z):
    return hashlib.sha256(z.detach().numpy().tobytes()).hexdigest()[:20]


def freeze(path):
    A=[archive(path,i) for i in range(12)]
    agents={}
    checks=[]
    t=time.process_time()
    for i in range(4):
        seed=7187+130*i
        pool=M.lineage(A[:6],seed)
        for name,editor in pool.items():
            # All teachers start with the exact same uninformed pupil.
            fresh=S.initial(torch.Generator().manual_seed(seed+7))
            pupil=M.train(editor,fresh,A[6:9],seed+8,12)
            stamps=[i,name,digest(editor),digest(pupil)]
            for role,p in [('direct',editor),('child',pupil)]:
                w=M.fit(p,A[9:],torch.Generator().manual_seed(seed+9)).detach()
                assert w.isfinite().all()
                stamps.append(digest(w))
                agents[i,name,role]=w
            checks.append(stamps)
    return agents,checks,time.process_time()-t


def recipients(i):
    # Transfer to fresh input histories. Novel chain programs and a nonlinear
    # correlation among three inputs. The aliases have no visible indicator.
    seed=TEST+3000*i
    f,g=generator(seed,i)
    gen=np.random.default_rng(seed+2680)
    for j in range(4):
        x=gen.uniform(-1,1,(152,5))
        a,b,c,d,e=gen.permutation(5)
        h=g(gen.normal(0,.21,2))
        if j>=2:
            slots=gen.permutation(48)[:8]
            tied=np.ones(56,bool)
            tied[8+slots]=False
            x[:56,e][tied]=np.sin(1.4*x[:56,a][tied]-.5*x[:56,b][tied])
        u,v,w,z=x[:,[e,b,c,d]].T
        truth=f(h(f(u,v),w),z) if j%2 else h(f(h(u,v),w),z)
        y=gen.choice([-1,1])*gen.uniform(.7,1.4)*truth+gen.uniform(-.5,.5)+gen.normal(0,.03,152)
        yield torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)


def one(i,agents):
    t=time.process_time()
    bank,direction=load(CACHE,TEST,i)
    rows=[]
    for j,(x,y) in enumerate(recipients(i)):
        who=(i%4,'self3','child')
        # First select and pay for exactly one response in production.
        hook=Ask('learned',agents[who],True)
        p=F.Explore(direction,screen_once=True,inquire=hook)
        h=host(x,y)
        art,tr,stats=r.E.research_episode(bank,h,1,None,policy=p)
        got=tr[0]['row']
        assert len(tr)==1 and stats['fits']==69600
        prior=r.E.deploy(tr[0]['before'],A.Host(x[:8],y[:8],x[8:56],None),None,None,x[56:])
        live=r.E.deploy(art,h,None,None,x[56:])
        # The grader now prices all 48 counterfactuals. No refit gets any
        # additional paid labels. The common features predate every purchase.
        event=hook.calls[0]
        features,loss=future(event,y[8:56],x[56:],y[56:])
        actual=float((live-y[56:]).square().mean())
        assert abs(float(loss[got])-actual)<2e-5
        ids={mode:int(Ask(mode)(x[:8],y[:8],x[8:56],event[1],
                   *params(event),*event[2:4],event[5],event[6],event[7]).argmax())
             for mode in ['variance','product','geometry']}
        names=list(agents)
        selected=[int((features@agents[a]).argmax()) for a in names]
        assert selected[names.index(who)]==got
        rows.append(dict(j=j,before=float((prior-y[56:]).square().mean()),live=got,actual=actual,
                         choices=selected,controls=ids,loss=loss.tolist()))
    return dict(i=i,rows=rows,cpu=time.process_time()-t)


def params(event):
    _,on,z,u,y,_,_,prior=event
    loss,a,b=A.fit(z,y,.03)
    p=(-loss/max(.005,1.6*float(loss.min())/(len(y)-2))+prior.log().repeat(len(z)//len(prior))).softmax(0)
    pred=a*u+b
    risk=(pred-p@pred).square().mean(1)
    return pred,p,int((risk+loss/len(y)).argmin()),loss


def report(data,names):
    assert [b['i'] for b in data]==list(range(16))
    rows=[q for b in data for q in b['rows']]
    assert all([q['j'] for q in b['rows']]==list(range(4)) for b in data)
    loss=np.array([q['loss'] for q in rows])
    ids=np.array([q['choices'] for q in rows]).T
    assert loss.shape==(64,48) and ids.shape==(88,64) and ids.min()>=0 and ids.max()<48
    use=lambda j:loss[np.arange(64),j]
    choices={tuple(name):idx for name,idx in zip(names,ids)}
    controls={k:use(np.array([q['controls'][k] for q in rows])) for k in rows[0]['controls']}
    controls['random']=loss.mean(1)
    controls['hindsight']=loss.min(1)
    controls['zero']=np.array([q['before'] for q in rows])
    blocks=lambda v:v.reshape(-1,16,4).mean((0,2))
    out=dict(cpu=sum(b['cpu'] for b in data),controls={k:float(z.mean()) for k,z in controls.items()})
    for role in ('direct','child'):
        def ix(k):
            return np.stack([choices[i,k,role] for i in range(4)])
        target=ix('self3')
        z=use(target)
        assert np.array_equal(ix('self1'),ix('frozen1'))
        q=out[role]={}
        for name in sorted(set(k[1] for k in names)):
            u=ix(name)
            dif=use(u)-z
            q[name]=dict(mean=float(use(u).mean()),delta=paired(blocks(dif)),changed=int((u!=target).sum()),
                         by_start=dif.mean(1).round(7).tolist())
        out[role+'_controls']={k:paired(blocks(v-z)) for k,v in controls.items()}
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        d=[json.loads(l) for f in sys.argv[2:] for l in open(f)]
        print(json.dumps(report(d,json.load(open('evidence/mentor_lock.json'))['names']),indent=2))
    else:
        agents,checks,cpu=freeze(sys.argv[2])
        if sys.argv[1]=='freeze':
            print(json.dumps(dict(checks=checks,names=list(agents),cpu=cpu),indent=1))
        else:
            assert checks==json.load(open('evidence/mentor_lock.json'))['checks']
            print('freeze CPU',cpu,file=sys.stderr)
            for i in map(int,sys.argv[3:]):
                print(json.dumps(one(i,agents),separators=(',',':')),flush=True)
