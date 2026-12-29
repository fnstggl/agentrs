"""Deployment evaluation. Run from root with one thread and local operation cache."""
from inquiry import *
from dataclasses import replace

TEST=7107000


def policies(path):
    return {'learned':Ask('learned',learn(path,range(12))),
            'repeated':Ask('learned',learn(path,list(range(3))*4)),
            'shuffled':Ask('learned',learn(path,range(12),True)),
            **{name:Ask(name) for name in ('variance','geometry','product')}}


def deploy(bank,p,x,y):
    start=time.process_time()
    h=host(x,y)
    art,tr,s=r.E.research_episode(bank,h,4,None,policy=p)
    assert len(h.y)==12 and s['fits']==143200
    def grade(a,k):
        blank=A.Host(h.X[:k],h.y[:k],h.offers,None)
        pred=r.E.deploy(a,blank,None,None,x[56:])
        return round(float((pred-y[56:]).square().mean()),8)
    curve=[grade(t['before'],8+i) for i,t in enumerate(tr)]+[grade(art,12)]
    return dict(curve=curve,locked=grade(tr[0]['before'],12),cpu=round(time.process_time()-start,5),
                ids=[q['row'] for q in tr],graph=art.tree,initial=tr[0]['before'].tree,
                forecasts=[[round(q[c],6) for c in ('forecast','alternative','variance','error')] for q in tr],
                fits=s['fits'])


def panel(i,arms):
    bank,v=load(CACHE,TEST,i)
    rows=[]
    for kind,j,x,y,perm in tasks(TEST+3000*i,i,True):
        p=F.Explore(v,carry=True)
        stats={}
        for name,q in arms.items():
            a=deploy(bank,replace(p,inquire=q),x,y)
            a['breaks']=sum(k in perm for k in a['ids'])
            stats[name]=a
        # Remove only the effect of outcomes on purchasing. The scoring
        # path receives the correct replies to the resulting questions.
        fake=deploy(bank,replace(p,inquire=arms['learned']),x,torch.cat([y[:8],y[:8].repeat(6),y[56:]]))
        forced=deploy(bank,replace(p,force=tuple(fake['ids'])),x,y)
        assert fake['ids'][0]==stats['learned']['ids'][0] and forced['ids']==fake['ids']
        forced['breaks']=sum(k in perm for k in forced['ids'])
        forced['shadow_cpu']=fake['cpu']
        stats['misdirected']=forced
        assert len({z['curve'][0] for z in stats.values()})==1
        rows.append(dict(kind=kind,j=j,arms=stats))
    return dict(i=i,rows=rows)


def summary(data):
    assert [b['i'] for b in data]==list(range(16))
    out={}
    for group in ['all','open','restricted']:
        blocks=[[q['arms'] for q in b['rows'] if group=='all' or q['kind']==group] for b in data]
        z=out[group]={}
        for arm in blocks[0][0]:
            table=lambda f:np.array([[f(q[arm]) for q in b] for b in blocks])
            w=table(lambda a:a['curve'])
            c=np.array([[q['learned']['curve'] for q in b] for b in blocks])
            z[arm]=dict(n=int(w.size//5),curve=w.mean((0,1)).round(7).tolist(),
                        held=float(table(lambda a:a['locked']).mean()),cpu=round(float(table(lambda a:a['cpu']).sum()),3),
                        missed=int((table(lambda a:a['breaks'])==0).sum()),bad=int((w[:,:,-1]>.10).sum()),
                        delta=paired((w[:,:,-1]-c[:,:,-1]).mean(1)),early=paired((w[:,:,1]-c[:,:,1]).mean(1)),
                        changed=sum(q[arm]['ids']!=q['learned']['ids'] for b in blocks for q in b))
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        data=[json.loads(line) for p in sys.argv[2:] for line in open(p)]
        print(json.dumps(summary(data),indent=2))
    else:
        t=time.process_time()
        arms=policies(sys.argv[1])
        print('train cpu',time.process_time()-t,file=sys.stderr)
        for i in map(int,sys.argv[2:]):
            print(json.dumps(panel(i,arms),separators=(',',':'),allow_nan=False),flush=True)
