"""Does optimizing the next teacher's effect give better research descendants?"""
from mentor_trial import *
from swm2.v3gpu import consequence as C

ORIGIN=8532000


def freeze_again(path):
    t=time.process_time()
    A=[archive(path,i) for i in range(12)]
    agents,checks,alignment={},[],[]
    for i in range(4):
        seed=15951+i*1301
        pool,traces=C.family(A[:6],seed)
        for name,editor in pool.items():
            pupil=C.student(editor,A[6:9],seed+501).detach()
            stamps=[i,name,digest(editor),digest(pupil)]
            for role,p in [('direct',editor),('child',pupil)]:
                w=M.fit(p,A[9:],C.rng(seed+502)).detach()
                assert w.isfinite().all()
                stamps.append(digest(w))
                agents[i,name,role]=w
            checks.append(stamps)
            if name in traces:
                a=np.array(traces[name])
                alignment.append([i,name,*np.median(a,axis=0).round(7).tolist(),int((a[:,2]<0).sum())])
        print('finished lineage',i,time.process_time()-t,file=sys.stderr,flush=True)
    return agents,dict(checks=checks,names=list(agents),alignment=alignment,cpu=time.process_time()-t)


def recipients_fresh(i):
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


def measure(i,agents):
    t=time.process_time()
    bank,direction=load(CACHE,ORIGIN,i)
    rows=[]
    for j,(x,y) in enumerate(recipients_fresh(i)):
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
        # Keep the nine true labels and refit the old executable.
        locked=r.E.deploy(tr[0]['before'],h,None,None,x[56:])
        forecast=[float(tr[0][k]) for k in ('forecast','alternative','error')]
        switches=dict(new_tree=tr[0]['before'].tree!=art.tree,
                      old_mse=float((locked-y[56:]).square().mean()),
                      changed_outputs=float((live-locked).abs().max()),forecast=forecast)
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
                         revision=switches,choices=selected,controls=ids,loss=loss.tolist()))
    return dict(i=i,rows=rows,cpu=time.process_time()-t)



def read_panel(data,names):
    assert [b['i'] for b in data]==list(range(16))
    assert all([r['j'] for r in b['rows']]==[0,1,2,3] for b in data)
    rows=[r for b in data for r in b['rows']]
    names=list(map(tuple,names))
    assert len(names)==112==len(set(names))
    table=np.array([r['loss'] for r in rows])
    assert table.shape==(64,48) and np.isfinite(table).all()
    acts=np.array([r['choices'] for r in rows]).T
    assert acts.shape==(112,64) and acts.min()>=0 and acts.max()<48
    for j,r in enumerate(rows):
        assert r['live']==r['choices'][names.index(((j//4)%4,'self3','child'))]
        assert abs(r['actual']-r['loss'][r['live']])<2e-5
    score=lambda a:table[np.arange(64),a]
    ctrl={k:score([r['controls'][k] for r in rows]) for k in ['variance','geometry','product']}
    ctrl.update(zero=np.array([r['before'] for r in rows]),hindsight=table.min(1),random=table.mean(1))
    blocks=lambda a:a.reshape(16,4).mean(1)
    gap=lambda v:paired(blocks(v.mean(0)))
    out=dict(cpu=sum(b['cpu'] for b in data),controls={k:float(v.mean()) for k,v in ctrl.items()})
    for role in ['child','direct']:
        def action(k):
            return np.stack([acts[names.index((j,k,role))] for j in range(4)])
        target=action('self3')
        loss=score(target)
        scores=out[role]={}
        for k in sorted(set(n[1] for n in names)):
            a=action(k)
            diff=score(a)-loss
            scores[k]=dict(mse=float(score(a).mean()),delta=gap(diff),
                          changed=int((target!=a).sum()),by_start=diff.mean(1).round(7).tolist())
        out[role+'_vs_fixed']={k:gap(v-loss) for k,v in ctrl.items()}
    live=np.array([r['actual'] for r in rows])
    old=np.array([r['revision']['old_mse'] for r in rows])
    out['live']=dict(changed=sum(r['revision']['new_tree'] for r in rows),
                     different=sum(r['revision']['changed_outputs']>1e-6 for r in rows),
                     actual=float(live.mean()),locked=float(old.mean()),delta=paired(blocks(old-live)))
    return out


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        print(json.dumps(freeze_again(sys.argv[2])[1],indent=1))
    elif sys.argv[1]=='read':
        lock=json.loads(Path('evidence/consequence_lock.json').read_text())
        rows=[json.loads(line) for f in sys.argv[2:] for line in Path(f).read_text().splitlines()]
        print(json.dumps(read_panel(rows,lock['names']),indent=1))
    else:
        lock=json.loads(Path('evidence/consequence_lock.json').read_text())
        agents,current=freeze_again(sys.argv[2])
        assert current['checks']==lock['checks'] and list(agents)==list(map(tuple,lock['names']))
        print('refreeze CPU',current['cpu'],file=sys.stderr)
        for i in map(int,sys.argv[3:]):
            print(json.dumps(measure(i,agents),separators=(',',':'),allow_nan=False),flush=True)
