"""Does paying for information about other offers beat buying maximum disagreement?"""
import sys,json,time
from dataclasses import replace
from refine_study import F,history,problem,generator,learned_bank,host,r,key,A,paired,np,torch


from protect import foreign,solve


def one(i):
    seed=5217000+3000*i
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
            pol=F.Explore(direction,carry=True)
            policies={k:replace(pol,design=k) for k in ('active','remote','frozen_remote','design')}
            arms={k:solve(bank,x,y,p) for k,p in policies.items()}
            assert len(set(q['eight'] for q in arms.values()))==1
            assert arms['remote']['path'][0]==arms['frozen_remote']['path'][0]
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
            for name in ('remote','active'):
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
