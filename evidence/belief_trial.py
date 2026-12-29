"""Locked one-purchase comparison against cheap and reopened alternatives."""
from imagined_study import *
ORIGIN=9552000


def new_problems(i):
    # Transfer to fresh input histories. Novel chain programs and a nonlinear
    # correlation among three inputs. The aliases have no visible indicator.
    seed=ORIGIN+3000*i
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


def block(i):
    t=time.process_time()
    bank,axis=load(CACHE,ORIGIN,i)
    rows=[]
    for x,y in new_problems(i):
        actor=Imagine(criterion='conditional')
        q=Ask('product',record=True)
        chosen={}
        def together(*args):
            chosen['product']=int(q(*args).argmax())
            chosen['variance']=int(Ask('variance')(*args).argmax())
            return actor(*args)
        h=host(x,y)
        t0=time.process_time()
        art,tr,stats=r.E.research_episode(bank,h,1,None,policy=F.Explore(axis,screen_once=True,inquire=together))
        before=tr[0]['before']
        assert stats['fits']==69600 and len(h.y)==9 and len(actor.calls)==1
        assert actor.calls[0]['fits']==2304000
        chosen['conditional']=tr[0]['row']
        def grade(program,current):
            return float((r.E.deploy(program,current,None,None,x[56:])-y[56:]).square().mean())
        actual=grade(art,h)
        tc=time.process_time()-t0
        # Compare a live product rule with additional search after purchase.
        t0=time.process_time()
        hp=host(x,y)
        other,to,counts=r.E.research_episode(bank,hp,1,None,policy=F.Explore(
            axis,carry=True,inquire=Ask('product')))
        assert to[0]['row']==chosen['product'] and counts['fits']==131200 and len(hp.y)==9
        reopened=grade(other,hp)
        tp=time.process_time()-t0
        # No further decisions after opening counterfactual outcomes.
        _,vals=future(q.calls[0],y[8:56],x[56:],y[56:])
        assert abs(float(vals[chosen['conditional']])-actual)<2.e-5
        rows.append(dict(before=grade(before,A.Host(x[:8],y[:8],x[8:56],None)),held=grade(before,h),
                         selected=chosen,reopened=reopened,actual=actual,tree_changed=art.tree!=before.tree,
                         forecast=float(actor.calls[0]['score'].neg().min()),
                         outcomes=vals.tolist(),live_cpu=tc,reopened_cpu=tp))
    return dict(i=i,rows=rows,cpu=time.process_time()-t)


def read_panel(data):
    assert [b['i'] for b in data]==list(range(16)) and all(len(b['rows'])==4 for b in data)
    out=dict(cpu=sum(b['cpu'] for b in data))
    for k,ix in [('all',slice(None)),('open',slice(0,2)),('restricted',slice(2,4))]:
        rows=[r for b in data for r in b['rows'][ix]]
        a={n:np.array([r['outcomes'][r['selected'][n]] for r in rows]) for n in ('product','variance','conditional')}
        for n in ('before','held','reopened'):
            a[n]=np.array([r[n] for r in rows])
        assert all(len(r['outcomes'])==48 and np.isfinite(r['outcomes']).all() for r in rows)
        assert max(abs(q-r['actual']) for q,r in zip(a['conditional'],rows))<2.e-5
        s=out[k]=dict(forecast=np.mean([r['forecast'] for r in rows]).item(),
                      changed=sum(r['tree_changed'] for r in rows),
                      live_cpu=sum(r['live_cpu'] for r in rows),reopened_cpu=sum(r['reopened_cpu'] for r in rows))
        for name,z in a.items():
            dif=(z-a['conditional']).reshape(16,-1).mean(1)
            s[name]=dict(mse=float(z.mean()),gain=paired(dif),wins=int((dif>0).sum()),without_best=float(np.sort(dif)[:-1].mean()))
    out['promote']=all(out['all'][k]['gain'][1]>0 and out['all'][k]['without_best']>0 for k in ('product','variance','reopened'))
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        data=[json.loads(l) for p in sys.argv[2:] for l in Path(p).read_text().splitlines()]
        print(json.dumps(read_panel(data),indent=1,allow_nan=False))
    else:
        for i in map(int,sys.argv[1:]):
            print(json.dumps(block(i),separators=(',',':'),allow_nan=False),flush=True)
