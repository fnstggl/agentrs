from audit_fresh import *
from repair_fresh import START_R,worlds


def verify_replies(h,i,v,x,y):
    assert len(v['ids'])==len(set(v['ids']))==len(v['trace'])
    for j,(forecast,alt,error) in zip(v['ids'],v['trace']):
        assert 0<=j<48 and abs(forecast-error-float(y[8+j]))<2.e-6


def analysis(data,main):
    assert len(data)==len(main)==16
    for i,(h,r) in enumerate(zip(data,main)):
        assert h['i']==r['i']==i and h['j']==i%4
        _,targets,_=worlds(START_R,i)
        for row,(x,y) in zip(r['rows'],targets):
            for v in row.values():
                verify_replies(h,i,v,x,y)
        for k in ('repair','flat'):
            v=h['arms'][k]
            lock=r['rows'][i%4][k]
            verify_replies(h,i,v,*targets[i%4])
            assert len(v['ids'])==24 and v['ids'][:4]==lock['ids']
            assert v['trace'][:4]==lock['trace'] and v['curve'][:5]==lock['loss']
            assert len(v['curve'])==25 and np.isfinite(v['curve']).all() and min(v['curve'])>=0
            assert v['fits']==1024672
            assert len(v['final'])==8 and all(sorted(leaves(t))==list(range(5)) for t in v['final'])
    ix=np.random.default_rng(975).integers(16,size=(5000,16))
    def ci(x):
        return [float(x.mean()),*np.quantile(x[ix].mean(1),[.025,.975]).tolist()]
    def a(k,name):
        return np.array([h['arms'][k][name] for h in data])
    out={}
    for k in ('repair','flat'):
        q=a(k,'curve')
        v={n:a(k,n) for n in ('held','once','repeated','restart')}
        z={}
        for limit in (.1,.03):
            hit=q<=limit
            first=np.where(hit.any(1),hit.argmax(1)+8,33)
            z[str(limit)]=dict(never=int((first==33).sum()),above=int((q[:,-1]>limit).sum()),first=first.tolist())
        out[k]=dict(curve=q.mean(0).tolist(),threshold=z,losses={j:float(x.mean()) for j,x in v.items()},
                    gain=ci(q[:,4]-q[:,-1]),revision=ci(v['held']-q[:,-1]),carry=ci(v['restart']-q[:,-1]),
                    evidence=ci(v['repeated']-v['restart']),unique=ci(v['once']-v['restart']),
                    cpu=float(a(k,'cpu').sum()))
    delta=a('flat','curve')-a('repair','curve')
    out.update(twelve=ci(delta[:,4]),end=ci(delta[:,-1]),growth=ci(delta[:,-1]-delta[:,4]),
               cpu=sum(r['cpu'] for r in data))
    return out


if __name__=='__main__':
    base=Path(__file__).parent
    main=read(sorted(base.glob('fresh_?.jsonl')))
    check(main,read([base/'repair_practice.jsonl']),read([base/'repair_banks.jsonl']))
    print(json.dumps(analysis(read(sys.argv[1:]),main),indent=1,allow_nan=False))
