"""Development transfer from two-instruction practice to three-instruction programs."""
from belief_trial import *
from swm2.v3gpu.grammar import Grammar
from dataclasses import replace


def practice(i,origin,n=12,invert=False):
    seed=origin+3000*i
    f,g=generator(seed,i)
    gen=np.random.default_rng(seed+2791)
    for j in range(n):
        x=gen.uniform(-1,1,(32,5))
        h=g(gen.normal(0,.21,2))
        a,b,c=x[:,gen.permutation(5)[:3]].T
        ops=(f,h)
        root=j%2
        y=ops[root](ops[root if invert else 1-root](a,b),c)
        y=gen.choice([-1,1])*gen.uniform(.7,1.4)*y+gen.uniform(-.5,.5)+gen.normal(0,.03,len(y))
        yield torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)


def learn_edges(bank,tasks):
    g=Grammar.empty()
    fits=0
    for x,y in tasks:
        g,k=g.observe(bank,x,y)
        fits+=k
    return g,fits


def measure(bank,policy,x,y,budget=4):
    start=time.process_time()
    h=host(x,y)
    art,tr,stats=r.E.research_episode(bank,h,budget,None,policy=policy)
    assert stats['fits']==61600*2+(budget+1)*4000
    assert len(tr)==budget and len(h.y)==8+budget
    ids=[v['row'] for v in tr]
    assert len(set(ids))==budget
    assert torch.equal(h.y[8:],y[8+torch.tensor(ids)])
    def score(p,n):
        fresh=A.Host(h.X[:n].clone(),h.y[:n].clone(),h.offers[:0],None)
        out=r.E.deploy(p,fresh,None,None,x[56:])
        return float((out-y[56:]).square().mean())
    obs=[v['before'] for v in tr]+[art]
    return dict(loss=[score(p,8+j) for j,p in enumerate(obs)],held=score(obs[0],len(h.y)),
                ids=ids,programs=[key(p) for p in obs],
                forecast=[[v['forecast'],v['alternative'],v['error']] for v in tr],
                fits=stats['fits'],cpu=time.process_time()-start)


def panel(i):
    start=time.process_time()
    bank,axis=load(CACHE,ORIGIN,i)
    mem,work=learn_edges(bank,practice(i,ORIGIN))
    p=F.Explore(axis,carry=True,inquire=Ask('product'),grammar=mem)
    rows=[]
    for x,y in new_problems(i):
        row={m:measure(bank,replace(p,transfer=m),x,y) for m in ('none','sign','both','reversed')}
        row['fixed']=measure(bank,replace(p,transfer='none',force=tuple(row['both']['ids'])),x,y)
        rows.append(row)
    return dict(i=i,counts=mem.counts.tolist(),fits=work,rows=rows,cpu=time.process_time()-start)


if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        print(json.dumps(panel(i),separators=(',',':'),allow_nan=False),flush=True)
