"""No dependency on the simulator or learning code. Use whole histories."""
from pathlib import Path
import sys,json
import numpy as np

ARMS=('live','two','four','flat','old','fixed','design','restart')


def read(paths):
    return [json.loads(l) for path in paths for l in Path(path).read_text().splitlines()]


def shape(t):
    if isinstance(t,int):
        assert 0<=t<5
        return 'x',[t]
    assert len(t)==3 and t[0] in (0,1)
    a,u=shape(t[1])
    b,v=shape(t[2])
    assert set(u).isdisjoint(v) and len(u+v)<=4
    return '('+a+b+')',u+v


def novel(v):
    return sum(shape(t)[0] not in ('(xx)','((xx)x)','(((xx)x)x)','((xx)(xx))') for t in v)/len(v)


def verify(data,banks):
    assert len(banks)==len(data)==20
    for i,(h,b) in enumerate(zip(data,banks)):
        assert h['i']==i==b['i'] and h['seed']==b['seed']==13639000+3000*i
        assert len(h['rows'])==4 and np.array(h['route']).shape==(2,2)
        assert np.isin(h['route'],[0,1]).all()
        for k in ('live','two','four'):
            a=np.array(h['counts'][k])
            assert a.shape==(2,2,2) and a.min()>=0 and abs(a.sum()-12)<.0001
        for row in h['rows']:
            assert set(row)==set(ARMS)
            for k,v in row.items():
                n=1 if k=='restart' else 5
                assert len(v['loss'])==n and len(v['trace'])==n-1
                assert all(len(tr)==3 and np.isfinite(tr).all() for tr in v['trace'])
                assert np.isfinite(v['loss']).all() and min(v['loss'])>=0
                assert (n==1 and v['held'] is None) or (n==5 and np.isfinite(v['held']) and v['held']>=0)
                assert v['fits']==(143180 if n==1 else 143200)
                assert len(v['ids'])==len(set(v['ids']))==4
                assert all(type(j) is int and 0<=j<48 for j in v['ids'])
                assert len(v['trees'])==2
                for z in v['trees']:
                    assert len(z)==8
                    if k=='old':
                        assert novel(z)==0
                    else:
                        for t in z:
                            shape(t)
            assert row['live']['ids']==row['fixed']['ids']==row['restart']['ids']
            for x,y in [('live','design'),('flat','fixed')]:
                assert row[x]['loss'][0]==row[y]['loss'][0]
                assert row[x]['trees'][0]==row[y]['trees'][0]
        assert h['rows'][1]['design']['ids']==h['rows'][2]['design']['ids']


def summary(data,banks):
    verify(data,banks)
    ix=np.random.default_rng(422).integers(20,size=(5000,20))
    def gap(a):
        z=a.reshape(20,-1).mean(1)
        return [float(z.mean()),*np.quantile(z[ix].mean(1),[.025,.975]).tolist()]
    def contrast(other,live):
        d=other-live
        a=gap(d)
        z=d.reshape(20,-1).mean(1)
        omit=float(np.sort(z)[:-1].mean())
        broken=gap(d[:,2])
        return dict(gain=a,omit=omit,broken=broken,chains=gap(d[:,:2]),balanced=gap(d[:,3]),
                    wins=int((z>0).sum()),ok=a[1]>0 and omit>0 and broken[0]>=-.01)
    table={}
    def pull(k,f):
        return np.array([[f(r[k]) for r in h['rows']] for h in data])
    curves={k:pull(k,lambda v:v['loss']) for k in ARMS}
    ref=curves['live']
    for k,a in curves.items():
        s=dict(avg=float(a.mean()),mse=a.mean((0,1)).tolist(),
               by_task=a.mean((0,2)).tolist(),final=gap(a[:,:,-1]-ref[:,:,-1]),
               above=int((a[:,:,-1]>.1).sum()),never=int((a.min(2)>.1).sum()),
               seconds=float(pull(k,lambda v:v['cpu']).sum()),
               grade=float(pull(k,lambda v:v['grade_cpu']).sum()),
               fits=int(pull(k,lambda v:v['fits']).sum()),
               new_shape=pull(k,lambda v:[novel(t) for t in v['trees']]).mean((0,1)).tolist())
        if k!='restart':
            hit=a<=.1
            first=np.where(hit.any(2),hit.argmax(2)+8,13)
            s.update(contrast(a,ref),growth=gap((a-ref)[:,:,-1]-(a-ref)[:,:,0]),
                     changed=int(np.any(pull(k,lambda v:v['ids'])!=pull('live',lambda v:v['ids']),2).sum()),
                     crossings=[int((first==j).sum()) for j in range(8,14)],
                     held=gap(pull(k,lambda v:v['held'])-a[:,:,-1]))
        table[k]=s
    sides={}
    for k in ('two','four','live'):
        counts=np.array([h['counts'][k] for h in data])
        truth=np.array([h['route'] for h in data])
        p=(counts+.5)/(counts.sum(3,keepdims=True)+1.)
        correct=np.take_along_axis(p,truth[...,None],axis=3).squeeze(3)
        sides[k]=dict(p=gap(correct),accuracy=gap((correct>.5)+.5*(correct==.5)))
    search=contrast(curves['old'],curves['flat'])
    return dict(scores=table,sides=sides,search=search,experience=all(table[k]['ok'] for k in ('two','four','flat')),
                bank_cpu=sum(h['cpu'] for h in banks),practice_cpu=sum(h['prior_cpu'] for h in data),
                study_cpu=sum(h['cpu'] for h in data))


if __name__=='__main__':
    results=summary(read(sys.argv[1:]),read([Path(__file__).with_name("weave_banks.jsonl")]))
    print(json.dumps(results,indent=1,allow_nan=False))
