"""Can diverse experience teach which operand a new computation belongs in?"""
from compact_trial import *
from swm2.v3gpu.weave import Routing,Restart,Quantiles

ORIGIN_W=13639000


def environments(origin,i):
    seed=origin+3000*i
    gen=np.random.default_rng(seed+2330)
    f,gate=generator(seed,i)
    # Independent conventions for the four parent/child relationships.
    route=gen.integers(2,size=(2,2))
    def attach(ops,p,q,u,v,flip=False):
        return ops[p](v,u) if route[p,q]^int(flip) else ops[p](u,v)
    def observe(x,y,scale,offset,noise):
        return torch.tensor(x,dtype=torch.float32),torch.tensor(scale*y+offset+noise,dtype=torch.float32)
    def inputs(n):
        x=gen.uniform(-1,1,(n,5))
        ops=(f,gate(gen.normal(0,.15,2)))
        args=x[:,gen.permutation(5)[:4]].T
        return x,ops,args,(gen.choice([-1,1])*gen.uniform(.7,1.4),gen.uniform(-.5,.5),gen.normal(0,.03,n))
    tasks=[]
    for _ in range(3):
        for t in gen.permutation(4):
            p,q=divmod(int(t),2)
            x,ops,(a,b,c,d),noise=inputs(32)
            tasks.append(observe(x,attach(ops,p,q,ops[q](a,b),c),*noise))
    targets=[]
    for k in range(2):
        x,ops,(a,b,c,d),noise=inputs(152)
        p,q,z=map(int,gen.integers(2,size=3))
        inner=attach(ops,q,z,ops[z](a,b),c)
        for flip in ([False] if not k else [False,True]):
            targets.append(observe(x,attach(ops,p,q,inner,d,flip),*noise))
    x,ops,(a,b,c,d),noise=inputs(152)
    p,q,z=map(int,gen.integers(2,size=3))
    targets.append(observe(x,ops[p](ops[q](a,b),ops[z](c,d)),*noise))
    return tasks,targets,route


def train(bank,tasks):
    m=Routing.empty()
    work=0
    for x,y in tasks:
        m,k=m.observe(bank,x,y)
        work+=k
    assert work==161280
    return m


def trial(bank,axis,m,x,y,force=(),design=False,restart=()):
    t=time.process_time()
    p=F.Explore(axis,carry=True,routing=m,exporter=Quantiles(),
                inquire=None if design else Ask('product'),
                design='design' if design else 'active',force=tuple(force))
    h=host(x,y)
    n=4
    if restart:
        assert len(set(restart))==4 and len(restart)==4
        for j in restart:
            h.buy(j)
        h.reveal=None
        n=0
        p=replace(p,routing=Restart(m.counts),width=124)
    art,tr,stat=r.E.research_episode(bank,h,n,None,policy=p)
    ids=list(restart) or [v['row'] for v in tr]
    assert len(ids)==len(set(ids))==4 and len(h.y)==12
    assert torch.equal(h.y[8:],y[8+torch.tensor(ids)])
    assert stat['fits']==(143180 if restart else 143200)
    programs=[v['before'] for v in tr]+[art]
    end=time.process_time()
    def score(a,j):
        fresh=A.Host(h.X[:j].clone(),h.y[:j].clone(),x[:0],None)
        return float((r.E.deploy(a,fresh,None,None,x[56:])-y[56:]).square().mean())
    loss=[score(a,12-j) for j,a in enumerate(reversed(programs))][::-1]
    held=score(programs[0],12) if n else None
    return dict(loss=loss,held=held,ids=ids,trace=[[v['forecast'],v['alternative'],v['error']] for v in tr],
                trees=[[a.tree for a in c.programs] for c in (programs[0],art)],
                cpu=end-t,grade_cpu=time.process_time()-end,fits=stat['fits'])


def panel_w(i,origin=ORIGIN_W):
    t=time.process_time()
    bank,axis=load(CACHE,origin,i)
    tasks,targets,route=environments(origin,i)
    groups={'live':train(bank,tasks),'two':train(bank,tasks[:2]*6),'four':train(bank,tasks[:4]*3),
            'flat':Routing.empty(),'old':None}
    overhead=time.process_time()-t
    records=[]
    for x,y in targets:
        row={k:trial(bank,axis,m,x,y) for k,m in groups.items()}
        ids=row['live']['ids']
        row['fixed']=trial(bank,axis,groups['flat'],x,y,force=ids)
        row['design']=trial(bank,axis,groups['live'],x,y,design=True)
        row['restart']=trial(bank,axis,groups['live'],x,y,restart=ids)
        assert row['fixed']['ids']==row['restart']['ids']==ids
        assert row['flat']['loss'][0]==row['fixed']['loss'][0]
        assert row['design']['loss'][0]==row['live']['loss'][0]
        records.append(row)
    return dict(i=i,seed=origin+3000*i,counts={k:groups[k].counts.tolist() for k in ('live','two','four')},
                route=route.tolist(),rows=records,prior_cpu=overhead,cpu=time.process_time()-t)


if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        print(json.dumps(panel_w(i),separators=(',',':'),allow_nan=False),flush=True)
