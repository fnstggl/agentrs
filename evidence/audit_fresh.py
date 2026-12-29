"""Paired whole-history replication. Do not use Python -O."""
from audit_motif import read,Path,sys,json,np,leaves

ARMS=('repair','original','deep','flat','repeat')


def check(data,p,b):
    assert len(data)==len(p)==len(b)==16
    for i,(h,m,c) in enumerate(zip(data,p,b)):
        assert i==m['i']==h['i']==c['i'] and h['seed']==c['seed']==m['seed']==18674000+3000*i
        assert len(h['rows'])==4 and h['cpu']>0
        for k in ('full','repeat','foreign'):
            a=np.array(m[k])
            assert a.shape==(2,4,4) and a.min()>=0 and a.sum()<=8.0001
        for r in h['rows']:
            assert set(r)==set(ARMS)
            for v in r.values():
                assert v['fits']==284192
                assert len(v['ids'])==len(set(v['ids']))==4 and all(type(i) is int and 0<=i<48 for i in v['ids'])
                assert np.shape(v['trace'])==(4,3) and np.isfinite(v['trace']).all()
                assert len(v['loss'])==5 and np.isfinite(v['loss']).all() and min(v['loss'])>=0
                assert len(v['final'])==8 and all(sorted(leaves(t))==list(range(5)) for t in v['final'])
                assert v['held']>=0 and np.isfinite(v['held'])
                assert min(v['cpu'],v['grade_cpu'])>0


def summary(data,p,b):
    check(data,p,b)
    ix=np.random.default_rng(451).integers(16,size=(5000,16))
    def stat(d):
        v=d.reshape(16,-1).mean(1)
        return [float(v.mean()),*np.quantile(v[ix].mean(1),[.025,.975]).tolist()]
    def array(k,field):
        return np.array([[r[k][field] for r in h['rows']] for h in data])
    ref=array('repair','loss')
    out={}
    for k in ARMS:
        a=array(k,'loss')
        d=a-ref
        g=stat(d)
        v=d.mean((1,2))
        omit=float(np.sort(v)[:-1].mean())
        end=stat(d[:,:,-1])
        hit=a<=.1
        first=np.where(hit.any(2),hit.argmax(2)+8,13)
        out[k]=dict(avg=float(a.mean()),curve=a.mean((0,1)).tolist(),
                    gain=g,omit=omit,wins=int((v>0).sum()),terminal=end,initial=stat(d[:,:,0]),
                    growth=stat(d[:,:,-1]-d[:,:,0]),ok=g[1]>0 and omit>0 and end[0]>=-.01,
                    aligned=stat(d[:,:2]),altered=stat(d[:,2]),branched=stat(d[:,3]),
                    first=[int((first==n).sum()) for n in range(8,14)],
                    above=int((a[:,:,-1]>.1).sum()),never=int((first==13).sum()),
                    held_gain=stat(array(k,'held')-a[:,:,-1]),cpu=float(array(k,'cpu').sum()),
                    grade_cpu=float(array(k,'grade_cpu').sum()),
                    different=int((array(k,'ids')!=array('repair','ids')).any(2).sum()))
    return dict(confirmed=out['original']['ok'] and out['deep']['ok'],
                transfer=out['flat']['ok'] and out['repeat']['ok'],scores=out,
                cpu=dict(bank=sum(h['cpu'] for h in b),prior=sum(h['cpu'] for h in p),test=sum(h['cpu'] for h in data)))


if __name__=='__main__':
    base=Path(__file__).parent
    print(json.dumps(summary(read(sys.argv[1:]),read([base/'repair_practice.jsonl']),
                             read([base/'repair_banks.jsonl'])),indent=1,allow_nan=False))
