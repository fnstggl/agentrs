"""Diagnostics for predictive weighting on four-input tasks, isolated from recipients."""
from credit_trial import *
from audit_credit import read

def stream_extended(i,origin):
    bank,axis=load(CACHE,origin,i)
    tasks=worlds(origin,i)[0]
    cat=catalogue(4,(4,))
    center=bank[0],E.move(bank[1],E.universal()[:1])
    delta,prior=F.edits(F.Explore(axis))
    ops=E.move(bank[1],delta)
    def emit(j):
        bits,u=divmod(j,len(cat[1]))
        return F.C.Program(cat[1][u],CV.signs(center,bits),.03)
    for x,y in tasks:
        # Nested support observations, plus an offer pool
        # disjoint from the 18 future outcomes that train the update.
        full=evaluate(bank,x[:12],E.universal(),cat)
        for n in (8,10,12):
            rank=A.fit(full[:,:,:n],y[:n],.03)[0].amin(0)
            programs=[emit(j) for j in rank.topk(32,largest=False).indices.tolist()]
            v=F.render(programs,x,ops)
            loss,a,b=A.fit(v[:,:n],y[:n],.03)
            feat=credit.features(v[:,:n],y[:n],a,b,a*v[:,12:30]+b,loss)
            yield feat,prior.log().repeat(32),a*v[:,30:]+b-y[30:],loss



def compress8(belief,error):
    ids=torch.searchsorted(belief.cumsum(0),(torch.arange(8)+.5)/8).clamp(max=len(belief)-1)
    return error[ids].mean(0).square().mean()


def compare(i,origin):
    t=time.process_time()
    w=torch.tensor(weights())
    out=[]
    for j,(feat,lp,error,loss) in enumerate(stream_extended(i,origin)):
        n=(8,10,12)[j%3]
        regular=-loss/max(.005,1.6*float(loss.min())/(n-2))
        base=-2.*feat[:,0]
        def use(cols):
            x=w.clone()
            x[cols]=0.
            return feat@x
        contrasts={'original':regular,'heavy':base,'learned':feat@w,'remove_scale':use([6,7,8,13]),
                   'remove_offers':use([9,10,11]), 'remove_loo':use([2,3,12]),
                   'remove_residual_tail':use([4,5,14])}
        rec={}
        for name,v in contrasts.items():
            belief=(lp+v).softmax(0)
            assert torch.isfinite(belief).all()
            rec[name]=[float((belief@error).square().mean()),float(compress8(belief,error))]
        out.append(rec)
    assert len(out)==24
    a={k:np.array([q[k] for q in out]).reshape(8,3,2).mean(0).tolist() for k in out[0]}
    return dict(origin=origin,i=i,curves=a,cpu=time.process_time()-t)


def analyze(data):
    assert len(data)==36
    report={}
    for origin,n in [(ORIGIN_ALLOC,16),(ORIGIN,20)]:
        rows=[q for q in data if q['origin']==origin]
        assert [q['i'] for q in rows]==list(range(n))
        arms={k:np.array([r['curves'][k] for r in rows]) for k in rows[0]['curves']}
        assert all(a.shape==(n,3,2) and np.isfinite(a).all() and a.min()>=0 for a in arms.values())
        if n==16:
            log=json.loads((BASE/'credit_weights.json').read_text())['trace']
            assert abs(log[0][1]-arms['heavy'][:,:,0].mean())<1e-6
            assert abs(log[-1][1]-arms['learned'][:,:,0].mean())<1e-6
        boot=np.random.default_rng(6571).integers(n,size=(10000,n))
        def delta(v):
            d=(v-arms['learned']).mean(1)
            return [d.mean(0).tolist(),*np.quantile(d[boot].mean(1),[.025,.975],axis=0).tolist()]
        report[str(origin)]=dict(average={k:v.mean((0,1)).tolist() for k,v in arms.items()},
                                curves={k:v.mean(0).tolist() for k,v in arms.items()},
                                gain={k:delta(v) for k,v in arms.items() if k!='learned'},
                                cpu=sum(row['cpu'] for row in rows),fits=n*24*30880)
    return report


if __name__=='__main__':
    if sys.argv[1]=='read':
        print(json.dumps(analyze(read([BASE/'credit_short.jsonl'])),indent=1,allow_nan=False))
    else:
        for origin,n in [(ORIGIN_ALLOC,16),(ORIGIN,20)]:
            for i in range(n):
                print(json.dumps(compare(i,origin),separators=(',',':'),allow_nan=False),flush=True)
