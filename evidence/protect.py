"""Does reserving one program beat a new screen and the simpler no-refresh solver?"""
import sys,json,time
from dataclasses import replace
from refine_study import F,history,problem,generator,learned_bank,host,r,key,A,paired,np,torch


def foreign(seed,f,g,j):
    # Different from the two matched-subtree constructions in edit_study.
    rng=np.random.default_rng(seed)
    x=rng.uniform(-1,1,(152,5))
    a,b,c,d=x[:,rng.choice(5,4,replace=False)].T
    y=f(g(a,b),f(c,d)) if not j else g(f(a,b),g(c,d))
    y=y*rng.choice([-1,1])*rng.uniform(.7,1.4)+rng.uniform(-.5,.5)+rng.normal(0,.03,len(x))
    return torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)


def solve(bank,x,y,p):
    h=host(x,y)
    tic=time.process_time()
    a,tr,s=r.E.research_episode(bank,h,4,None,policy=p)
    def grade(prog,n):
        fresh=A.Host(h.X[:n],h.y[:n],h.offers,None)
        pred=r.E.deploy(prog,fresh,None,None,x[56:])
        return round(float((pred-y[56:]).square().mean()),8)
    assert len(tr)==4 and s['fits']==(81600 if p.screen_once else 143200)
    return dict(eight=grade(tr[0]['before'],8),prior=grade(tr[-1]['before'],12),
                loss=grade(a,12),fits=s['fits'],cpu=time.process_time()-tic,
                before=tr[-1]['selected'],after=key(a),
                path=[[q['row'],round(q['forecast'],6),round(q['error'],6)] for q in tr])


def one(i):
    seed=4170000+3000*i
    tic=time.process_time()
    f,g=generator(seed,i)
    _,_,bank=learned_bank(seed,i)
    rng=np.random.default_rng(seed+1800)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    direction=history(seed,g,v,bank[1])[-1].direction()
    practice=time.process_time()-tic
    rows=[]
    for j in range(2):
        a=rng.choice([-1,1])*rng.uniform(.12,.48)
        for mode,u in [('related',v),('changed',np.array([-v[1],v[0]]))]:
            # Cross the nesting orientation with the composition across histories.
            novel=(i+j)%2
            x,y=(foreign if novel else problem)(seed+2200+j,f,g(a*u),j)
            pol=F.Explore(direction)
            alt=replace(pol,mode='uniform')
            policies=dict(saved=replace(pol,carry=True),restart=pol,static=replace(pol,screen_once=True),
                          blind=replace(alt,carry=True),blind_static=replace(alt,screen_once=True),
                          blind_restart=alt)
            arms={k:solve(bank,x,y,p) for k,p in policies.items()}
            for keys in [('saved','restart','static'),('blind','blind_restart','blind_static')]:
                a0=arms[keys[0]]
                for k in keys:
                    assert all(a0[z]==arms[k][z] for z in ['eight','path','before','prior'])
            rows.append(dict(mode=mode,j=j,novel=novel,arms=arms))
    return dict(i=i,seed=seed,cpu=time.process_time()-tic,practice=practice,rows=rows)


def report(data):
    assert [b['i'] for b in data]==list(range(12))
    out=dict(cpu=sum(b['cpu'] for b in data),practice=sum(b['practice'] for b in data))
    for kind in ('all','same_nesting','other_nesting','changed','related'):
        other=lambda q:kind=='all' or kind==q['mode'] or kind==['same_nesting','other_nesting'][q['novel']]
        table=lambda f:np.array([[f(q['arms']) for q in b['rows'] if other(q)] for b in data])
        d=out[kind]={}
        for k in data[0]['rows'][0]['arms']:
            z=table(lambda a:a[k]['loss'])
            d[k]=dict(mean=float(z.mean()),eight=float(table(lambda a:a[k]['eight']).mean()),
                       tail=int((z>.4).sum()),fits=int(table(lambda a:a[k]['fits']).sum()),
                       cpu=float(table(lambda a:a[k]['cpu']).sum()))
            for name in ('saved','blind'):
                gap=(z-table(lambda a:a[name]['loss'])).mean(1)
                d[k][name]=paired(gap)
                d[k][name+'_wins']=int((gap>0).sum())
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        print(json.dumps(report([json.loads(l) for p in sys.argv[2:] for l in open(p)]),indent=2))
    else:
        for i in map(int,sys.argv[1:]):
            print(json.dumps(one(i),separators=(',',':')),flush=True)
