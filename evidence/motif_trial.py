"""Longer programs from histories with balanced counts of local edges."""
from weave_trial import *
from swm2.v3gpu.motif import Motifs
from pathlib import Path

START_M=15946000


def worlds(origin,i,foreign=False,*,recipient_seed=None):
    seed=origin+3000*i
    f,gate=generator(seed,i)
    gen=np.random.default_rng(seed+2723)
    links=np.array([gen.permutation(4) for _ in range(2)])
    if foreign:
        alt=np.random.default_rng(seed+2772)
        links=np.array([alt.permutation(4) for _ in range(2)])
    def material(n,d):
        x=gen.uniform(-1,1,(n,d))
        ops=(f,gate(gen.normal(0,.15,2)))
        args=x[:,gen.permutation(d)].T
        noise=gen.choice([-1,1])*gen.uniform(.7,1.4),gen.uniform(-.5,.5),gen.normal(0,.03,n)
        return x,args,ops,noise
    def sample(t,y):
        x,_,_,(a,b,e)=t
        return torch.tensor(x,dtype=torch.float32),torch.tensor(a*y+b+e,dtype=torch.float32)
    def call(op,side,internal,leaf):
        return op(leaf,internal) if side else op(internal,leaf)
    def chain(t,j,longer=False,alter=0):
        _,args,ops,_=t
        q,j=divmod(j,4)
        p,u=divmod(j,2)
        r,v=divmod(links[q,j],2)
        a,b,c,d=args[:4]
        val=ops[r](a,b)
        if longer:
            s,w=divmod((links[r,2*q+v]+alter)%4,2)
            val=call(ops[r],w,ops[s](a,b),args[4])
        return sample(t,call(ops[p],u,call(ops[q],v,val,c),d))
    practice=[chain(material(48,4),int(j)) for j in gen.permutation(8)]
    if recipient_seed is not None:
        gen=np.random.default_rng(recipient_seed)
    a,b=material(152,5),material(152,5)
    j,k=map(int,gen.integers(8,size=2))
    c=material(152,5)
    _,(u,v,w,z,t),ops,_=c
    p,q,r,s=[ops[int(i)] for i in gen.integers(2,size=4)]
    targets=[chain(a,j,True),chain(b,k,True),chain(b,k,True,int(gen.integers(1,4))),
             sample(c,p(q(u,v),r(s(w,z),t)))]
    return practice,targets,links


def infer(i,origin=START_M):
    t=time.process_time()
    bank,_=load(CACHE,origin,i)
    tasks,_,links=worlds(origin,i)
    def acquire(stream):
        m=Motifs.empty()
        for x,y in stream:
            m,k=m.observe(bank,x,y)
            assert k==26880
        return m.counts.tolist()
    return dict(i=i,seed=origin+3000*i,full=acquire(tasks),repeat=acquire(tasks[:2]*4),
                foreign=acquire(worlds(origin,i,True)[0]),links=links.tolist(),cpu=time.process_time()-t)


def episode(bank,axis,x,y,m,force=()):
    t=time.process_time()
    p=F.Explore(axis,carry=True,routing=m,exporter=Quantiles(),inquire=Ask('product'),force=tuple(force))
    h=host(x,y)
    art,tr,stats=r.E.research_episode(bank,h,4,None,policy=p)
    assert stats['fits']==284192
    ids=[v['row'] for v in tr]
    assert len(ids)==len(set(ids))==4 and torch.equal(h.y[8:],y[8+torch.tensor(ids)])
    stop=time.process_time()
    def grade(a,n):
        blank=A.Host(h.X[:n],h.y[:n],x[:0],None)
        return float((r.E.deploy(a,blank,None,None,x[56:])-y[56:]).square().mean())
    curve=[grade(v['before'],8+j) for j,v in enumerate(tr)]+[grade(art,12)]
    return dict(ids=ids,trace=[[v['forecast'],v['alternative'],v['error']] for v in tr],
                loss=curve,held=grade(tr[0]['before'],12),final=[z.tree for z in art.programs],
                fits=stats['fits'],cpu=stop-t,grade_cpu=time.process_time()-stop)


def panel(i,records,origin=START_M):
    t=time.process_time()
    bank,axis=load(CACHE,origin,i)
    _,targets,links=worlds(origin,i)
    assert records[i]['seed']==origin+3000*i
    m=Motifs(torch.tensor(records[i]['full']))
    modes=dict(live=m,repeat=Motifs(torch.tensor(records[i]['repeat'])),independent=replace(m,mode='independent'),
               foreign=Motifs(torch.tensor(records[i]['foreign'])),flat=Motifs.empty())
    out=[]
    for x,y in targets:
        row={k:episode(bank,axis,x,y,v) for k,v in modes.items()}
        row['fixed']=episode(bank,axis,x,y,modes['flat'],row['live']['ids'])
        assert row['flat']['loss'][0]==row['fixed']['loss'][0]
        assert row['fixed']['ids']==row['live']['ids']
        out.append(row)
    return dict(i=i,rows=out,cpu=time.process_time()-t)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        fn=infer
    elif sys.argv[1]=='test':
        records=[json.loads(s) for s in Path(__file__).with_name('motif_practice.jsonl').read_text().splitlines()]
        assert [h['i'] for h in records]==list(range(16))
        fn=lambda i:panel(i,records)
    else:
        raise ValueError('mode')
    for i in map(int,sys.argv[2:]):
        print(json.dumps(fn(i),separators=(',',':'),allow_nan=False),flush=True)
