"""Frozen transfer and compressed program deployment. See compact_plan.md."""
from grammar_study import *
from swm2.v3gpu.compact import Export

START=11871300


def targets(i):
    seed=START+3000*i
    f,g=generator(seed,i)
    gen=np.random.default_rng(seed+2168)
    # Cross two shapes with a matching and a violated edge rule. Do not
    # share the actual inputs, noise or replies across recipients.
    for j in range(4):
        x=gen.uniform(-1,1,(152,5))
        cols=gen.permutation(5)
        if j in (1,2):
            keep=np.ones(56,bool)
            keep[8+gen.permutation(48)[:8]]=False
            t=x[:56]
            t[keep,cols[0]]=np.tanh(1.75*t[keep,cols[4]]+.75*t[keep,cols[1]])
        a,b,c,d=x[:,cols[:4]].T
        h=g(gen.normal(0,.19,2))
        u,v=(f,h) if (i+j//2)%2 else (h,f)
        if j%2:
            u,v=v,u
        if j<2:
            y=u(v(u(a,b),c),d) if j==0 else u(v(v(a,b),c),d)
        else:
            y=u(v(a,b),v(c,d)) if j==2 else u(v(a,b),u(c,d))
        y=gen.choice([-1,1])*gen.uniform(.7,1.4)*y+gen.uniform(-.5,.5)+gen.normal(0,.03,len(x))
        yield torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)


def run(bank,axis,x,y,grammar,mode,n=4,forced=()):
    t=time.process_time()
    export=Export()
    p=F.Explore(axis,carry=True,inquire=Ask('product'),grammar=grammar,transfer=mode,
                exporter=export,force=forced)
    h=host(x,y)
    art,tr,stat=r.E.research_episode(bank,h,n,None,policy=p)
    ids=[v['row'] for v in tr]
    assert len(ids)==len(set(ids))==n and len(h.y)==n+8
    assert torch.equal(h.y[8:],y[8+torch.tensor(ids)])
    assert len(export.history)==n+1 and art is export.history[-1][0]['anchor']
    assert stat['fits']==61600*(1+(n+3)//4)+4000*(1+n)
    t1=time.process_time()
    def grade(m,j):
        blank=A.Host(h.X[:8+j].clone(),h.y[:8+j].clone(),h.offers[:0],None)
        return float((r.E.deploy(m,blank,None,None,x[56:])-y[56:]).square().mean())
    curves={k:[grade(entry[k],j) for j,(entry,_) in enumerate(export.history)]
            for k in export.history[0][0]}
    assert curves['anchor'][-1]==grade(art,n)
    return dict(loss=curves,held=grade(export.history[0][0]['anchor'],n),
                ids=ids,forecast=[[v['forecast'],v['alternative'],v['error']] for v in tr],
                distinct=[len(set(numbers['anchor'])) for _,numbers in export.history],
                fits=stat['fits'],cpu=t1-t,grade_cpu=time.process_time()-t1)


def batch(i):
    start=time.process_time()
    bank,axis=load(CACHE,START,i)
    mem,work=learn_edges(bank,practice(i,START))
    short=list(practice(i,START,n=2))
    replay,work2=learn_edges(bank,short*6)
    assert work==work2==80640
    t=time.process_time()
    rows=[]
    for x,y in targets(i):
        live=run(bank,axis,x,y,mem,'both')
        row=dict(live=live,neutral=run(bank,axis,x,y,mem,'none'),
                 replay=run(bank,axis,x,y,replay,'both'),
                 fixed=run(bank,axis,x,y,mem,'none',forced=tuple(live['ids'])))
        assert row['fixed']['ids']==live['ids']
        assert row['fixed']['loss']['anchor'][0]==row['neutral']['loss']['anchor'][0]
        rows.append(row)
    return dict(i=i,counts=mem.counts.tolist(),replayed=replay.counts.tolist(),rows=rows,
                prior_cpu=t-start,cpu=time.process_time()-start)


if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        print(json.dumps(batch(i),separators=(',',':'),allow_nan=False),flush=True)
