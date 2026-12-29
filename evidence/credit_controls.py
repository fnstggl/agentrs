"""Matched current-row reference and judge-only wiring ablation. No solver import from results."""
from credit_trial import *
from audit_credit import records
from motif_judge import judge
from weave_reference import mixture


def controls(h):
    i=h['i']
    t=time.process_time()
    bank,axis=load(CACHE,ORIGIN,i)
    delta,_=F.edits(F.Explore(axis))
    op=E.move(bank[1],delta)
    def nest(z):
        return z if type(z) is int else (z[0],nest(z[1]),nest(z[2]))
    rows=[]
    for q,(tree,x,y,_) in zip(h['rows'],judge(i,ORIGIN)):
        # Generate only after deployment on each method's true purchases.
        def mse(v):
            return float((v-y[56:]).square().mean())
        def idx(key):
            return list(range(8))+[j+8 for j in q[key]['ids']]
        ids=dict(eight=list(range(8)),original=idx('original'),learned=idx('learned'),
                 heavy=idx('heavy'),passive=list(range(12)),long=list(range(32)))
        gp={k:mse(mixture(x[j],y[j],x[56:])) for k,j in ids.items()}
        # Is the wiring exported with these same measurements capable of a good
        # answer under any of the available discrete orientations and edits?
        # Use hindsight solely as a diagnostic of representation coverage.
        wired={}
        for key in ['original','same','learned','heavy']:
            seen=idx(key)
            graphs=list(dict.fromkeys(map(nest,q[key]['graphs'])))
            batch=[F.C.Program(w,CV.signs(bank,b),.03) for w in graphs for b in range(4)]
            v=F.render(batch,x[seen+list(range(56,len(y)))],op)
            _,a,b=A.fit(v[:,:12],y[seen],.03)
            err=(a*v[:,12:]+b-y[56:]).square().mean(1)
            assert err.shape==(500*len(graphs),)
            wired[key]=dict(count=len(graphs),best_single=float(err.min()),
                            truth=nest(tree) in graphs)
        rows.append(dict(gp=gp,wire=wired))
    return dict(i=i,rows=rows,cpu=time.process_time()-t)


def review(data):
    assert [h['i'] for h in data]==list(range(20))
    u=np.random.default_rng(6571).integers(20,size=(10000,20))
    def stat(d):
        v=d.mean(1)
        return [float(v.mean()),*np.quantile(v[u].mean(1),[.025,.975]).tolist()]
    def pull(fn):
        return np.array([[fn(q) for q in h['rows']] for h in data])
    gp={k:pull(lambda q:q['gp'][k]) for k in data[0]['rows'][0]['gp']}
    names=('original','same','learned','heavy')
    cap={k:pull(lambda q:q['wire'][k]['best_single']) for k in names}
    counts={k:pull(lambda q:q['wire'][k]['count']) for k in names}
    return dict(gp={k:float(v.mean()) for k,v in gp.items()},
                gp_over_passive={k:stat(gp['passive']-gp[k]) for k in ('original','learned','heavy')},
                gp_change=stat(gp['original']-gp['learned']),
                best_single={k:float(v.mean()) for k,v in cap.items()},
                reachable_change=stat(cap['original']-cap['same']),
                unique_wirings={k:float(v.mean()) for k,v in counts.items()},
                cpu=sum(h['cpu'] for h in data),fits=int(sum(v.sum() for v in counts.values()))*500,
                gp_configurations=20*4*6*465)


if __name__=='__main__':
    if sys.argv[1]=='read':
        rows=[json.loads(l) for l in (BASE/'credit_controls.jsonl').read_text().splitlines()]
        print(json.dumps(review(rows),indent=1,allow_nan=False))
    else:
        data=records()
        assert len(data)==20
        for h in data:
            print(json.dumps(controls(h),allow_nan=False,separators=(',',':')),flush=True)
