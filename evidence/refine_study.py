"""Can a broad alternative survive alongside a strong learned prior?"""
import sys,time,json
from dataclasses import replace
from edit_study import generator,history,problem,learned_bank,host,A,r,key,paired,np,torch
from swm2.v3gpu import refine as F


def run_arm(bank,x,y,policy):
    start=time.process_time()
    h=host(x,y)
    p,tr,s=r.E.research_episode(bank,h,24,None,policy=policy)
    assert len(h.y)==32 and s['fits']==61600*7+4000*25
    ids=[q['row'] for q in tr]
    assert len(set(ids))==24
    def score(art,n):
        b=A.Host(h.X[:n],h.y[:n],h.offers,None)
        pred=r.E.deploy(art,b,None,None,x[56:])
        return round(float((pred-y[56:]).square().mean()),8)
    # Query access begins after the last action.
    curve=[score(tr[i]['before'],8+i) for i in (0,4,8,16)]+[score(p,32)]
    old=score(tr[0]['before'],32)
    return dict(loss=curve,held=old,first=key(tr[0]['before']),last=key(p),
                path=[[q['row'],round(q['forecast'],5),round(q['alternative'],5),
                       round(q['error'],5),round(q['mass'],5)] for q in tr],
                cpu=time.process_time()-start,**s)


def panel(i):
    seed=2629000+i*3000
    start=time.process_time()
    f,create=generator(seed,i)
    _,_,bank=learned_bank(seed,i)
    t=time.process_time()
    rng=np.random.default_rng(seed+1800)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    u=np.array([-v[1],v[0]])
    main=history(seed,create,v,bank[1])
    replay=history(seed,create,v,bank[1],True)
    policy=F.Explore(main[-1].direction())
    policies=dict(soft=policy,uniform=replace(policy,mode='uniform'),
                  narrow=replace(policy,mode='narrow'),
                  replay=replace(policy,direction=replay[-1].direction()),
                  open=replace(policy,design='open'))
    teach=time.process_time()-t
    rows=[]
    for j in range(2):
        amount=rng.choice([-1,1])*rng.uniform(.12,.48)
        for kind,direction in [('related',v),('changed',u)]:
            x,y=problem(seed+2200+j,f,create(direction*amount),j)
            arms={k:run_arm(bank,x,y,p) for k,p in policies.items()}
            assert arms['soft']['path'][0]==arms['open']['path'][0]
            rows.append(dict(j=j,mode=kind,arms=arms))
    return dict(i=i,seed=seed,cpu=time.process_time()-start,practice=t-start,teach=teach,rows=rows)


def analyze(data):
    assert [b['i'] for b in data]==list(range(12))
    out={k:sum(b[k] for b in data) for k in ('cpu','practice','teach')}
    for kind in ('related','changed','pooled'):
        def table(fn):
            return np.array([[fn(z['arms']) for z in b['rows'] if kind=='pooled' or z['mode']==kind] for b in data])
        L=table(lambda a:a['soft']['loss'])
        result=out[kind]={}
        for k in data[0]['rows'][0]['arms']:
            Y=table(lambda a:a[k]['loss'])
            d=(Y-L).mean(1)
            result[k]=dict(curve=Y.mean((0,1)).tolist(),vs_soft=[paired(q) for q in d.T],
                wins=int((d[:,-1]>0).sum()),fit_count=int(table(lambda a:a[k]['fits']).sum()),
                cpu=table(lambda a:a[k]['cpu']).sum().item())
        result['held_minus_final']=paired((table(lambda a:a['soft']['held'])-L[:,:,-1]).mean(1))
        result['ray_mass']=table(lambda a:[a['soft']['path'][j][4] for j in (0,4,8,16,23)]).mean((0,1)).tolist()
        result['benefit']=paired((L[:,:,0]-L[:,:,-1]).mean(1))
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        print(json.dumps(analyze([json.loads(l) for p in sys.argv[2:] for l in open(p)]),indent=2,allow_nan=False))
    else:
        for i in map(int,sys.argv[1:]):
            print(json.dumps(panel(i),separators=(',',':'),allow_nan=False),flush=True)
